"""How much of the loss is the bid-ask gap, and does liquidity remove it?

Fixed before the run (options-costs-v1):
- liquid means the 50 highest 60-day dollar volumes known at the decision close,
  with a decision spread of at most 5% on the option bought or sold;
- three prices for the same trades: midpoint without fees, half the gap plus
  fees, and the full gap plus fees. Only the last one can be traded for certain;
- only trades with the contracts' own closing quotes are compared, so no price is estimated;
- a policy passes if its full-cost 95% interval is above zero in 2022-2025 and in 2026.
Both periods have been used in earlier studies, so a pass would only earn a paper trial.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import protocol as P
from .spreads import FEES
from .walkforward import JUDGE_YEAR, predict_years, summarize

RUN_ID = "options-costs-v1"
LIQUID_NAMES, LIQUID_SPREAD = 50, 0.05
LEVELS = {"midpoint": 0.0, "half gap": 0.5, "full gap": 1.0}


def dollar_volume_rank(adjusted: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Rank by trailing dollar volume, 1 is the largest. Adjustments cancel in the product."""

    return (adjusted * volume).rolling(60, min_periods=40).mean().rank(axis=1, ascending=False)


def _fill(bid, ask, share: float, buying: bool):
    middle, half = (bid + ask) / 2, (ask - bid) / 2
    return middle + share * half if buying else middle - share * half


def bought_return(frame: pd.DataFrame, share: float) -> pd.Series:
    fee = P.FEE if share else 0.0
    paid = _fill(frame["entry_bid"], frame["entry_ask"], share, True) * P.MULTIPLIER + fee
    got = (_fill(frame["exit_bid"], frame["exit_ask"], share, False) * P.MULTIPLIER - fee).clip(lower=0)
    return got / paid - 1


def spread_return(frame: pd.DataFrame, share: float) -> pd.Series:
    fee = FEES if share else 0.0
    received = _fill(frame["short_open"], frame["short_open_ask"], share, False) - _fill(frame["long_open_bid"], frame["long_open"], share, True)
    cost = _fill(frame["short_close_bid"], frame["short_close"], share, True) - _fill(frame["long_close"], frame["long_close_ask"], share, False)
    cost = cost.clip(lower=0).clip(upper=frame["width"])
    risk = (frame["width"] - received) * P.MULTIPLIER + fee
    return ((received - cost) * P.MULTIPLIER - fee).clip(lower=-risk) / risk


def study(books: dict, ranks: pd.DataFrame) -> dict:
    report: dict = {"run_id": RUN_ID, "books": {}}
    long_ranks = ranks.stack()
    for book, (frame, features, returns) in books.items():
        scored, _ = predict_years(frame, features)
        scored = scored[scored["exit_source"] == "quote"].copy()
        keys = pd.MultiIndex.from_arrays([scored["date"], scored["act_symbol"]])
        scored["liquid"] = (long_ranks.reindex(keys).to_numpy() <= LIQUID_NAMES) & (scored["spread"] <= LIQUID_SPREAD)
        for level, share in LEVELS.items():
            scored[level] = returns(scored, share)
        rows = {}
        for group, part in (("all", scored), ("liquid", scored[scored["liquid"]])):
            trees = part[part["score_boosted_trees"] > 0]
            for side, chosen in (("everything", part), ("calls", part[part["call_put"] == "Call"]), ("puts", part[part["call_put"] == "Put"]),
                                 ("model expects profit", trees)):
                daily = chosen.groupby("date")[list(LEVELS)].mean()
                judge = daily.index.year == JUDGE_YEAR
                rows[f"{group}: {side}"] = {
                    "trades": len(chosen), "days": len(daily),
                    **{level: {"selection": summarize(daily[level][~judge]) if (~judge).sum() > 1 else None,
                               "judge": summarize(daily[level][judge]) if judge.sum() > 1 else None} for level in LEVELS},
                }
        report["books"][book] = rows
    report["passes"] = [
        f"{book} / {name}" for book, rows in report["books"].items() for name, row in rows.items()
        if row["full gap"]["selection"] and row["full gap"]["judge"]
        and row["full gap"]["selection"]["low"] > 0 and row["full gap"]["judge"]["low"] > 0
    ]
    return report


def render(report: dict) -> str:
    def cell(row: dict | None) -> str:
        return "n/a" if row is None else f"{row['mean']:+.1%} ({row['low']:+.1%} to {row['high']:+.1%})"

    lines = [f"# {report['run_id']}", "", "Mean return per trade by decision day, out of sample, with 95% intervals. Same trades at three fill prices.", "",
             f"**Policies that pass at full cost: {', '.join(report['passes']) or 'none'}.**"]
    for book, rows in report["books"].items():
        lines += ["", f"## {book}", "", "| Trades | Count | Period | Midpoint, no fees | Half gap | Full gap |", "| --- | --- | --- | --- | --- | --- |"]
        for name, row in rows.items():
            for period, key in (("2022-2025", "selection"), ("2026", "judge")):
                lines.append(f"| {name} | {row['trades']} | {period} | " + " | ".join(cell(row[level][key]) for level in LEVELS) + " |")
    return "\n".join(lines + [""])
