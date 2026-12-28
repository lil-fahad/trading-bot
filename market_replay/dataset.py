"""Turn daily chains and stock bars into labelled, point-in-time samples."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from . import protocol as P

CONTRACT = ["act_symbol", "expiration", "strike", "call_put"]
FEATURES = [
    "side", "delta", "days", "iv", "spread", "log_mid", "iv_rv20", "iv_rv60", "iv_change", "skew",
    "ret1", "ret5", "ret20", "ret60", "ret120", "ret252", "rv20", "rv60", "volume_ratio", "from_high", "log_price",
    "side_ret5", "side_ret20", "side_ret60", "market_ret5", "market_ret20", "market_rv20", "side_market_ret20",
]


def clean_chain(chain: pd.DataFrame, counts: Counter | None = None) -> pd.DataFrame:
    """Drop quotes that could not have been traded. Every removal is counted."""

    counts = Counter() if counts is None else counts
    counts["rows"] += len(chain)
    for column in ("strike", "bid", "ask", "delta", "vol"):
        chain[column] = pd.to_numeric(chain[column], errors="coerce")
    bad = {
        "missing_value": chain[["strike", "bid", "ask"]].isna().any(axis=1),
        "no_ask": chain["ask"] <= 0,
        "crossed": chain["bid"] > chain["ask"],
        "negative": chain["bid"] < 0,
    }
    keep = pd.Series(True, index=chain.index)
    for reason, mask in bad.items():
        counts[reason] += int((mask & keep).sum())
        keep &= ~mask
    chain = chain[keep]
    duplicated = chain.duplicated(CONTRACT)
    counts["duplicate"] += int(duplicated.sum())
    return chain[~duplicated]


def adjusted_closes(bars: pd.DataFrame, splits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Raw closes, split-adjusted closes, and volume as date x symbol tables.

    Adjustment uses every split, but only ever enters features as ratios of
    two closes, where a later split cancels out.
    """

    raw = bars.pivot(index="date", columns="act_symbol", values="close").sort_index()
    volume = bars.pivot(index="date", columns="act_symbol", values="volume").reindex_like(raw)
    adjusted = raw.copy()
    for row in splits.itertuples():
        if row.act_symbol in adjusted.columns and row.to_factor > 0 and row.for_factor > 0:
            earlier = adjusted.index < row.ex_date
            adjusted.loc[earlier, row.act_symbol] *= row.for_factor / row.to_factor
            volume.loc[earlier, row.act_symbol] *= row.to_factor / row.for_factor
    return raw, adjusted, volume


def stock_features(adjusted: pd.DataFrame, volume: pd.DataFrame, market: str = "SPY") -> dict[str, pd.DataFrame]:
    """Trailing features only: row t uses rows up to and including t."""

    log_returns = np.log(adjusted).diff()
    out = {f"ret{span}": adjusted / adjusted.shift(span) - 1 for span in (1, 5, 20, 60, 120, 252)}
    for span in (20, 60):
        out[f"rv{span}"] = log_returns.rolling(span, min_periods=span).std() * np.sqrt(252)
    out["volume_ratio"] = volume.rolling(5).mean() / volume.rolling(60).mean()
    out["from_high"] = adjusted / adjusted.rolling(252, min_periods=120).max() - 1
    for name, source in (("market_ret5", "ret5"), ("market_ret20", "ret20"), ("market_rv20", "rv20")):
        series = out[source][market]
        out[name] = pd.DataFrame({column: series for column in adjusted.columns})
    return out


def pick_candidates(chain: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """At most one call and one put per symbol, chosen without looking at outcomes."""

    frame = chain.copy()
    frame["days"] = (frame["expiration"] - day).dt.days
    frame["mid"] = (frame["bid"] + frame["ask"]) / 2
    frame["spread"] = (frame["ask"] - frame["bid"]) / frame["mid"]
    size = frame["delta"].abs()
    frame = frame[
        size.between(*P.DELTA_RANGE) & frame["days"].between(*P.DAYS_RANGE)
        & (frame["mid"] >= P.MIN_MID) & (frame["spread"] <= P.MAX_SPREAD) & (frame["bid"] > 0) & (frame["vol"] > 0)
    ].copy()
    if frame.empty:
        return frame
    frame["distance"] = (frame["days"] - P.TARGET_DAYS).abs() / P.TARGET_DAYS + (frame["delta"].abs() - P.TARGET_DELTA).abs()
    frame = frame.sort_values(["distance", *CONTRACT]).drop_duplicates(["act_symbol", "call_put"])
    frame["side"] = np.where(frame["call_put"] == "Call", 1.0, -1.0)
    return frame


def neighbour_bids(wanted: pd.DataFrame, chain: pd.DataFrame, *, skip_self: bool = False) -> np.ndarray:
    """Bid implied by the nearest quoted strikes of the same expiry, or NaN outside them.

    The archive samples strikes by delta, so a contract can drop out for a day.
    Option values are log-concave in strike, so the geometric interpolation used
    here sits at or below the true curve. ``skip_self`` ignores a contract's own
    quote, which is how the method is checked against known prices.
    """

    groups = {
        key: (rows["strike"].to_numpy(), rows["bid"].to_numpy())
        for key, rows in chain[chain["bid"] > 0].sort_values("strike").groupby(["act_symbol", "expiration", "call_put"], observed=True)
    }
    out = np.full(len(wanted), np.nan)
    for index, row in enumerate(wanted[CONTRACT].itertuples(index=False)):
        found = groups.get((row.act_symbol, row.expiration, row.call_put))
        if found is None:
            continue
        strikes, bids = found
        low = np.searchsorted(strikes, row.strike, side="left") - 1
        high = np.searchsorted(strikes, row.strike, side="right" if skip_self else "left")
        if low < 0 or high >= len(strikes):
            continue
        weight = (row.strike - strikes[low]) / (strikes[high] - strikes[low])
        out[index] = np.exp((1 - weight) * np.log(bids[low]) + weight * np.log(bids[high]))
    return out


def label(candidates: pd.DataFrame, entry: pd.DataFrame, exit_: pd.DataFrame, exit_close: pd.Series) -> pd.DataFrame:
    """Net return from buying at the observed ask and selling at the bid.

    ``exit_source`` says where the sale price came from:
    ``quote`` the contract's own bid; ``neighbours`` interpolated from the same
    expiry that day; ``intrinsic`` a floor, when the strike lies beyond every
    quote or the whole symbol has gone; ``untracked`` the archive no longer
    follows that expiry, which is a calendar fact, so there is no outcome.
    """

    columns = [*CONTRACT, "bid", "ask"]
    out = candidates.merge(
        entry[columns].rename(columns={"bid": "entry_bid", "ask": "entry_ask"}), on=CONTRACT, how="left"
    ).merge(exit_[columns].rename(columns={"bid": "exit_bid", "ask": "exit_ask"}), on=CONTRACT, how="left")
    spread = (out["entry_ask"] - out["entry_bid"]) / ((out["entry_ask"] + out["entry_bid"]) / 2)
    out["filled"] = out["entry_ask"].notna() & (out["entry_bid"] > 0) & (spread <= P.MAX_FILL_SPREAD)
    intrinsic = (out["side"] * (out["act_symbol"].map(exit_close) - out["strike"])).clip(lower=0)
    nearby = neighbour_bids(out, exit_)
    tracked = set(zip(exit_["act_symbol"], exit_["expiration"]))
    symbols = set(exit_["act_symbol"])
    has_expiry = np.array([key in tracked for key in zip(out["act_symbol"], out["expiration"])], dtype=bool)
    has_symbol = out["act_symbol"].isin(symbols).to_numpy()
    out["exit_source"] = np.select(
        [out["exit_bid"].notna(), ~np.isnan(nearby), has_symbol & ~has_expiry], ["quote", "neighbours", "untracked"], "intrinsic"
    )
    out["exit_value"] = np.select(
        [out["exit_source"] == "quote", out["exit_source"] == "neighbours", out["exit_source"] == "intrinsic"],
        [out["exit_bid"], np.maximum(nearby, 0), intrinsic], np.nan,
    )
    out["exit_check"] = np.where(out["exit_source"] == "quote", neighbour_bids(out, exit_, skip_self=True) / out["exit_bid"], np.nan)
    paid = out["entry_ask"] * P.MULTIPLIER + P.FEE
    received = (out["exit_value"] * P.MULTIPLIER - P.FEE).clip(lower=0)
    out["net_return"] = np.where(out["exit_value"].isna(), np.nan, received / paid - 1)
    return out


def attach_features(
    frame: pd.DataFrame, day: pd.Timestamp, stock: dict[str, pd.DataFrame], raw: pd.DataFrame, previous_iv: pd.Series | None
) -> pd.DataFrame:
    out = frame.copy()
    for name, table in stock.items():
        out[name] = out["act_symbol"].map(table.loc[day])
    out["iv"] = out["vol"]
    out["log_mid"], out["log_price"] = np.log(out["mid"]), np.log(out["act_symbol"].map(raw.loc[day]))
    out["iv_rv20"], out["iv_rv60"] = out["iv"] / out["rv20"], out["iv"] / out["rv60"]
    by_symbol = out.pivot_table(index="act_symbol", columns="call_put", values="iv").reindex(columns=["Call", "Put"])
    out["skew"] = out["act_symbol"].map(by_symbol["Put"] - by_symbol["Call"])
    out["iv_change"] = np.nan if previous_iv is None else out["iv"] / out["act_symbol"].map(previous_iv) - 1
    for name in ("ret5", "ret20", "ret60", "market_ret20"):
        out[f"side_{name}"] = out["side"] * out[name]
    return out.replace([np.inf, -np.inf], np.nan)


def schedule(sessions: list[pd.Timestamp], observed: set[pd.Timestamp]) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Decision, purchase, and sale days. Depends on the calendar, never on prices."""

    position = {day: index for index, day in enumerate(sessions)}
    days = [day for day in sessions if day in observed]
    out, index = [], 0
    while index + 1 < len(days):
        decision, entry = days[index], days[index + 1]
        if position[entry] - position[decision] > P.MAX_ENTRY_DELAY:
            index += 1
            continue
        exit_index = next((i for i in range(index + 2, len(days)) if position[days[i]] - position[entry] >= P.HOLD_SESSIONS), None)
        if exit_index is None:
            break
        if position[days[exit_index]] - position[entry] <= P.MAX_HOLD:
            out.append((decision, entry, days[exit_index]))
        index = exit_index - 1
    return out


def build(plan, load_chain, raw, stock, split_dates: dict[str, list[pd.Timestamp]], log=lambda text: None):
    """Walk the schedule once. ``load_chain(day)`` returns that day's chain."""

    counts, frames, previous_iv = Counter(), [], None
    for day, entry_day, exit_day in plan:
        counts["decision_days"] += 1
        if any(value not in raw.index for value in (day, entry_day, exit_day)):
            counts["decision_days_without_stock_data"] += 1
            previous_iv = None
            continue
        chains = [load_chain(value) for value in (day, entry_day, exit_day)]
        candidates = pick_candidates(clean_chain(chains[0], counts), day)
        if candidates.empty:
            continue
        featured = attach_features(candidates, day, stock, raw, previous_iv)
        previous_iv = candidates.groupby("act_symbol")["vol"].mean()
        # A split re-strikes the contract, so its quotes no longer match the same key.
        affected = {symbol for symbol, dates in split_dates.items() if any(day < value <= exit_day for value in dates)}
        counts["dropped_for_split"] += int(featured["act_symbol"].isin(affected).sum())
        featured = featured[~featured["act_symbol"].isin(affected)]
        labelled = label(featured, clean_chain(chains[1]), clean_chain(chains[2]), raw.loc[exit_day])
        counts["candidates"] += len(labelled)
        counts["unfilled"] += int((~labelled["filled"]).sum())
        labelled = labelled[labelled["filled"]].copy()
        unknown = labelled["net_return"].isna()
        counts["no_outcome"] += int(unknown.sum())
        for source, number in labelled["exit_source"].value_counts().items():
            counts[f"exit_{source}"] += int(number)
        labelled = labelled[~unknown]
        labelled["date"], labelled["entry_date"], labelled["exit_date"] = day, entry_day, exit_day
        frames.append(labelled)
        if len(frames) % 25 == 0:
            log(f"{day.date()} cohorts={len(frames)} samples={sum(map(len, frames))}")
    if not frames:
        raise ValueError("No decision day had complete data.")
    return pd.concat(frames, ignore_index=True), counts
