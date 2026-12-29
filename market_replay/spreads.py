"""Defined-risk credit spreads on observed quotes: sell about 0.30 delta, buy about 0.15.

Opening sells at the bid and buys at the ask; closing does the reverse. When a
leg has no quote on the closing day it is priced against the trade, never for it.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from . import protocol as P
from .dataset import CONTRACT, attach_features, clean_chain, neighbour_bids

SHORT_DELTA, SHORT_RANGE = 0.30, (0.20, 0.40)
LONG_DELTA, LONG_RANGE = 0.15, (0.08, 0.22)
MIN_SHORT_MID = 0.30
MAX_SHORT_SPREAD = 0.15
MIN_CREDIT = 0.10  # of the strike width, at the decision close
FEES = 4 * P.FEE
KEY = ["act_symbol", "expiration", "call_put"]


def pick_spreads(chain: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """At most one put spread and one call spread per symbol, chosen without outcomes."""

    frame = chain[chain["bid"].gt(0) & chain["vol"].gt(0)].copy()
    frame["days"] = (frame["expiration"] - day).dt.days
    frame["mid"] = (frame["bid"] + frame["ask"]) / 2
    frame["spread"] = (frame["ask"] - frame["bid"]) / frame["mid"]
    frame = frame[frame["days"].between(*P.DAYS_RANGE)]
    size = frame["delta"].abs()
    short = frame[size.between(*SHORT_RANGE) & frame["mid"].ge(MIN_SHORT_MID) & frame["spread"].le(MAX_SHORT_SPREAD)].copy()
    short["gap"] = (short["delta"].abs() - SHORT_DELTA).abs() + (short["days"] - P.TARGET_DAYS).abs() / P.TARGET_DAYS
    short = short.sort_values(["gap", *CONTRACT]).drop_duplicates(["act_symbol", "call_put"])
    wing = frame[size.between(*LONG_RANGE)].copy()
    wing["wing_gap"] = (wing["delta"].abs() - LONG_DELTA).abs()
    wing = wing[[*KEY, "strike", "bid", "ask", "wing_gap"]].rename(columns={"strike": "long_strike", "bid": "long_bid", "ask": "long_ask"})
    pairs = short.merge(wing, on=KEY)
    pairs["side"] = np.where(pairs["call_put"] == "Call", 1.0, -1.0)
    pairs["width"] = pairs["side"] * (pairs["long_strike"] - pairs["strike"])
    pairs["credit"] = pairs["bid"] - pairs["long_ask"]
    pairs = pairs[(pairs["width"] > 0) & (pairs["credit"] >= MIN_CREDIT * pairs["width"]) & (pairs["credit"] < pairs["width"])]
    return pairs.sort_values(["wing_gap", *CONTRACT, "long_strike"]).drop_duplicates(["act_symbol", "call_put"]).copy()


def costly_asks(wanted: pd.DataFrame, chain: pd.DataFrame) -> np.ndarray:
    """Upper estimate of an unquoted ask. Prices are convex and monotonic in strike.

    Between two quoted strikes the straight line lies on or above the curve.
    Beyond the last out-of-the-money quote, that quote is itself an upper bound.
    Beyond the in-the-money end there is no bound here, so the result is NaN.
    """

    groups = {key: (rows["strike"].to_numpy(), rows["ask"].to_numpy())
              for key, rows in chain.sort_values("strike").groupby(KEY, observed=True)}
    out = np.full(len(wanted), np.nan)
    for index, row in enumerate(wanted[CONTRACT].itertuples(index=False)):
        found = groups.get((row.act_symbol, row.expiration, row.call_put))
        if found is None:
            continue
        strikes, asks = found
        if strikes[0] <= row.strike <= strikes[-1]:
            out[index] = np.interp(row.strike, strikes, asks)
        elif row.call_put == "Call" and row.strike > strikes[-1]:
            out[index] = asks[-1]
        elif row.call_put == "Put" and row.strike < strikes[0]:
            out[index] = asks[0]
    return out


def _quotes(frame: pd.DataFrame, chain: pd.DataFrame, strike: str, names: tuple[str, str]) -> pd.DataFrame:
    quotes = chain[[*CONTRACT, "bid", "ask"]].rename(columns={"strike": strike, "bid": names[0], "ask": names[1]})
    return frame.merge(quotes, on=["act_symbol", "expiration", strike, "call_put"], how="left")


def label_spreads(pairs: pd.DataFrame, entry: pd.DataFrame, exit_: pd.DataFrame) -> pd.DataFrame:
    """Net profit divided by the most the spread could lose, fees included."""

    out = _quotes(pairs, entry, "strike", ("short_open", "short_open_ask"))
    out = _quotes(out, entry, "long_strike", ("long_open_bid", "long_open"))
    out = _quotes(out, exit_, "strike", ("short_close_bid", "short_close"))
    out = _quotes(out, exit_, "long_strike", ("long_close", "long_close_ask"))
    received = out["short_open"] - out["long_open"]
    market = (out["short_open_ask"] - out["short_open"]) / ((out["short_open_ask"] + out["short_open"]) / 2)
    out["filled"] = received.gt(0) & received.lt(out["width"]) & market.le(P.MAX_FILL_SPREAD)

    tracked = set(zip(exit_["act_symbol"], exit_["expiration"]))
    symbols = set(exit_["act_symbol"])
    has_expiry = np.array([key in tracked for key in zip(out["act_symbol"], out["expiration"])], dtype=bool)
    quoted = out["short_close"].notna() & out["long_close"].notna()
    short_leg, long_leg = out[CONTRACT], out[[*KEY, "long_strike"]].rename(columns={"long_strike": "strike"})
    buy_back = out["short_close"].fillna(pd.Series(costly_asks(short_leg, exit_), index=out.index))
    sell_out = out["long_close"].fillna(pd.Series(neighbour_bids(long_leg, exit_), index=out.index)).fillna(0.0)
    # No price for the short leg while its symbol trades means it went deep in the money; a vanished symbol is unknown.
    cost = (buy_back - sell_out).fillna(out["width"]).clip(lower=0).clip(upper=out["width"])
    out["exit_source"] = np.select(
        [quoted, has_expiry, out["act_symbol"].isin(symbols).to_numpy()], ["quote", "estimated", "untracked"], "vanished")
    cost = cost.where(out["exit_source"] != "untracked")
    risk = (out["width"] - received) * P.MULTIPLIER + FEES
    out["net_return"] = ((received - cost) * P.MULTIPLIER - FEES).clip(lower=-risk) / risk
    out["risk_dollars"], out["received"] = risk, received
    out["credit_share"], out["width_share"] = out["credit"] / out["width"], np.nan
    return out


EXTRA_FEATURES = ["credit_share", "width_share"]


def build_spreads(plan, load_chain, raw, stock, split_dates, log=lambda text: None):
    """Same calendar and features as the long-option replay, different trade."""

    counts, frames, previous_iv = Counter(), [], None
    for day, entry_day, exit_day in plan:
        if any(value not in raw.index for value in (day, entry_day, exit_day)):
            previous_iv = None
            continue
        today, opening, closing = (clean_chain(load_chain(value)) for value in (day, entry_day, exit_day))
        pairs = pick_spreads(today, day)
        if pairs.empty:
            continue
        featured = attach_features(pairs, day, stock, raw, previous_iv)
        previous_iv = pairs.groupby("act_symbol")["vol"].mean()
        affected = {symbol for symbol, dates in split_dates.items() if any(day < value <= exit_day for value in dates)}
        featured = featured[~featured["act_symbol"].isin(affected)]
        out = label_spreads(featured, opening, closing)
        out["width_share"] = out["width"] / out["act_symbol"].map(raw.loc[day])
        counts["candidates"] += len(out)
        counts["unfilled"] += int((~out["filled"]).sum())
        out = out[out["filled"]]
        for source, number in out["exit_source"].value_counts().items():
            counts[f"exit_{source}"] += int(number)
        out = out[out["net_return"].notna()].copy()
        out["date"], out["entry_date"], out["exit_date"] = day, entry_day, exit_day
        frames.append(out)
        if len(frames) % 50 == 0:
            log(f"spreads {day.date()} cohorts={len(frames)} samples={sum(map(len, frames))}")
    if not frames:
        raise ValueError("No spread could be built.")
    return pd.concat(frames, ignore_index=True), counts
