"""The most traded names only: is a tight market enough?

options-liquid-v2, fixed before any result. v1 stopped without one, and showed
why large names were missing from the earlier studies: the archive follows
expiries about 2, 4, 6, and 8 weeks out. After a one-week hold a weekly expiry
is between those points and has no quote, so mostly names with monthly expiries
survived. This study therefore
- opens an option about four weeks out and closes it two weeks later, when the
  same expiry is on the archive's two-week point;
- opens at the quotes of the decision snapshot itself, where the contract is known;
- closes at its own quote, or else at one interpolated from the same expiry that
  day: bids low, asks high, and intrinsic value beyond the last quoted strike;
- uses the 50 highest trailing dollar volumes, known at the decision.
Deciding and filling on one snapshot is slightly generous, since the signal and
the price arrive together. A policy passes if its full-cost 95% interval is above
zero in 2022-2025 and again in 2026.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from . import protocol as P
from .costs import LEVELS, LIQUID_NAMES, LIQUID_SPREAD, bought_return, spread_return
from .dataset import CONTRACT, FEATURES, attach_features, clean_chain, neighbour_bids, pick_candidates
from .spreads import EXTRA_FEATURES, KEY, costly_asks, pick_spreads
from .walkforward import JUDGE_YEAR, predict_years, summarize

RUN_ID = "options-liquid-v2"
INDEX_FUNDS = ("SPY", "QQQ", "IWM", "DIA")
TOP = 5
HOLD_DAYS, MAX_HOLD_DAYS, MIN_DAYS = 14, 17, 21  # calendar days


def closing_quotes(legs: pd.DataFrame, exit_: pd.DataFrame, exit_close: pd.Series) -> pd.DataFrame:
    """Bid and ask for each leg at the close, with the source of the price."""

    legs = legs[CONTRACT].reset_index(drop=True)
    out = legs.merge(exit_[[*CONTRACT, "bid", "ask"]], on=CONTRACT, how="left")
    sign = np.where(out["call_put"] == "Call", 1.0, -1.0)
    intrinsic = (sign * (out["act_symbol"].map(exit_close) - out["strike"])).clip(lower=0)
    tracked = set(zip(exit_["act_symbol"], exit_["expiration"]))
    known = np.array([key in tracked for key in zip(out["act_symbol"], out["expiration"])], dtype=bool)
    out["quoted"] = out["bid"].notna()
    bid = out["bid"].fillna(pd.Series(neighbour_bids(legs, exit_))).fillna(intrinsic)
    ask = out["ask"].fillna(pd.Series(costly_asks(legs, exit_))).fillna(intrinsic)
    out["bid"], out["ask"] = bid.where(known), np.maximum(ask, bid).where(known)
    return out


def schedule_fortnights(sessions, observed) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Back-to-back holds of two weeks, set by the calendar and never by prices."""

    days = [day for day in sessions if day in observed]
    out, index = [], 0
    while index < len(days):
        later = next((i for i in range(index + 1, len(days)) if (days[i] - days[index]).days >= HOLD_DAYS), None)
        if later is None:
            break
        if (days[later] - days[index]).days <= MAX_HOLD_DAYS:
            out.append((days[index], days[later]))
            index = later
        else:
            index += 1
    return out


def build_liquid(plan, load_chain, raw, stock, ranks: pd.DataFrame, split_dates, log=lambda text: None):
    counts, books, previous_iv = Counter(), {"bought options": [], "credit spreads": []}, None
    for day, exit_day in plan:
        if day not in raw.index or exit_day not in raw.index:
            previous_iv = None
            continue
        names = set(ranks.columns[ranks.loc[day] <= LIQUID_NAMES])
        split = {symbol for symbol, dates in split_dates.items() if any(day < value <= exit_day for value in dates)}
        today, closing = (clean_chain(chain[chain["act_symbol"].isin(names - split)].copy()) for chain in (load_chain(day), load_chain(exit_day)))
        close, seen_iv = raw.loc[exit_day], None
        today = today[(today["expiration"] - day).dt.days >= MIN_DAYS]
        for book, picked in (("bought options", pick_candidates(today, day)), ("credit spreads", pick_spreads(today, day))):
            if picked.empty:
                continue
            frame = attach_features(picked, day, stock, raw, previous_iv).reset_index(drop=True)
            if book == "bought options":
                seen_iv = picked.groupby("act_symbol")["vol"].mean()
                leg = closing_quotes(frame, closing, close)
                frame["entry_bid"], frame["entry_ask"] = frame["bid"], frame["ask"]
                frame["exit_bid"], frame["exit_ask"], frame["exit_quoted"] = leg["bid"], leg["ask"], leg["quoted"]
                frame["net_return"] = bought_return(frame, 1.0)
            else:
                short = closing_quotes(frame, closing, close)
                wing = closing_quotes(frame[[*KEY, "long_strike"]].rename(columns={"long_strike": "strike"}), closing, close)
                frame["short_open"], frame["short_open_ask"] = frame["bid"], frame["ask"]
                frame["long_open_bid"], frame["long_open"] = frame["long_bid"], frame["long_ask"]
                frame["short_close_bid"], frame["short_close"] = short["bid"], short["ask"]
                frame["long_close"], frame["long_close_ask"] = wing["bid"], wing["ask"]
                frame["exit_quoted"] = short["quoted"] & wing["quoted"]
                frame["credit_share"] = frame["credit"] / frame["width"]
                frame["width_share"] = frame["width"] / frame["act_symbol"].map(raw.loc[day])
                # Unknown legs give NaN, not the zero that clipping would produce.
                missing = short["bid"].isna() | wing["bid"].isna()
                frame["net_return"] = spread_return(frame, 1.0).where(~missing)
            counts[f"{book}: opened"] += len(frame)
            counts[f"{book}: expiry not followed"] += int(frame["net_return"].isna().sum())
            frame = frame[frame["net_return"].notna()].copy()
            counts[f"{book}: own closing quote"] += int(frame["exit_quoted"].sum())
            counts[f"{book}: interpolated close"] += int((~frame["exit_quoted"]).sum())
            frame["date"], frame["entry_date"], frame["exit_date"] = day, day, exit_day
            books[book].append(frame)
        previous_iv = seen_iv
    return {book: pd.concat(frames, ignore_index=True) for book, frames in books.items() if frames}, counts


def study_liquid(books: dict[str, pd.DataFrame]) -> dict:
    report: dict = {"run_id": RUN_ID, "books": {}}
    for book, frame in books.items():
        sold = book == "credit spreads"
        returns, features = (spread_return, FEATURES + EXTRA_FEATURES) if sold else (bought_return, FEATURES)
        scored, _ = predict_years(frame, features)
        for level, share in LEVELS.items():
            scored[level] = returns(scored, share)
        ranked = scored.sort_values(["date", "score_blend", "act_symbol", "call_put"], ascending=[True, False, True, True])
        groups = {
            "everything": scored, "calls": scored[scored["call_put"] == "Call"], "puts": scored[scored["call_put"] == "Put"],
            f"spread up to {LIQUID_SPREAD:.0%}": scored[scored["spread"] <= LIQUID_SPREAD],
            "index funds": scored[scored["act_symbol"].isin(INDEX_FUNDS)],
            f"model's best {TOP} a day": ranked.groupby("date").head(TOP),
            "model expects profit": scored[scored["score_boosted_trees"] > 0],
        }
        rows = {}
        for name, part in groups.items():
            daily = part.groupby("date")[list(LEVELS)].mean()
            judge = daily.index.year == JUDGE_YEAR
            rows[name] = {"trades": len(part), "days": len(daily), **{
                level: {"selection": summarize(daily[level][~judge]) if (~judge).sum() > 1 else None,
                        "judge": summarize(daily[level][judge]) if judge.sum() > 1 else None} for level in LEVELS}}
        quoted = frame[frame["exit_quoted"]]
        report["books"][book] = rows
        report.setdefault("quoted_only", {})[book] = {
            "trades": len(quoted), "full gap": summarize(quoted.groupby("date")["net_return"].mean()) if len(quoted) else None}
    report["passes"] = [f"{book} / {name}" for book, rows in report["books"].items() for name, row in rows.items()
                        if row["full gap"]["selection"] and row["full gap"]["judge"]
                        and min(row["full gap"]["selection"]["low"], row["full gap"]["judge"]["low"]) > 0]
    return report
