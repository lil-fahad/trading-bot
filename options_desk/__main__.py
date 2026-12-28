"""Backtest the options grid on local index and VIX files. No network and no orders."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from strategy_lab.research import judge, performance, render_markdown, simple_returns

from .backtest import SIGNALS, STRUCTURES, run


def load_series(path: Path) -> dict[date, float]:
    """Read ``date`` and ``close`` columns, in any letter case."""

    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [{key.lower(): value for key, value in row.items() if key} for row in csv.DictReader(handle)]
    if not rows or not {"date", "close"} <= rows[0].keys():
        raise ValueError(f"{path} needs date and close columns.")
    series = {date.fromisoformat(row["date"]): float(row["close"]) for row in rows}
    if len(series) != len(rows) or not all(0 < value < float("inf") for value in series.values()):
        raise ValueError(f"{path} has duplicate dates or non-positive closes.")
    return series


def align(days: list[date], vix: dict[date, float]) -> tuple[list[float], int]:
    """VIX per index session. A rare gap reuses the previous level, never a later one."""

    levels: list[float] = []
    carried = streak = 0
    for day in days:
        if day in vix:
            levels.append(vix[day])
            streak = 0
            continue
        carried, streak = carried + 1, streak + 1
        if not levels or streak > 3 or carried > max(1, len(days) // 200):
            raise ValueError(f"VIX has too many missing index sessions, for example {day}.")
        levels.append(levels[-1])
    return levels, carried


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="options_desk", description=__doc__)
    parser.add_argument("--index", type=Path, required=True, help="S&P 500 index closes: date,close")
    parser.add_argument("--vix", type=Path, required=True, help="VIX closes: date,close")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-trials", type=int, default=0, help="Other configurations already tried on this data")
    args = parser.parse_args(argv)
    try:
        index, vix = load_series(args.index), load_series(args.vix)
        days = sorted(index)
        levels, carried = align(days, vix)
        # One contract on index/10 is the size of an SPY contract.
        closes = [index[day] / 10 for day in days]
        implied = [level / 100 for level in levels]
        returns, trials = {}, []
        for signal_name, signal in SIGNALS.items():
            for structure in STRUCTURES:
                name = f"{signal_name}:{structure.name}"
                equity, trades = run(days, closes, implied, signal, structure)
                returns[name] = simple_returns(equity)
                wins = sum(trade.pnl > 0 for trade in trades)
                trials.append({
                    "strategy": name, **performance(returns[name]), "closed_trades": len(trades),
                    "win_rate": round(wins / len(trades), 4) if trades else None,
                    "exits": dict(Counter(trade.reason for trade in trades)),
                })
        report = judge(returns, simple_returns(closes), days, gap=22, extra_trials=args.extra_trials)
        report.update(
            symbols=["S&P 500 index / 10"], trials=trials, costs_note="ask to buy, bid to sell, fee per contract",
            vix_sessions_carried_forward=carried,
            pricing="Black-Scholes at the VIX level; no volatility skew; not historical option quotes",
        )
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "options.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        text = render_markdown(report)
        (args.output / "options.md").write_text(text, encoding="utf-8")
        print(text)
        return 0
    except (ValueError, KeyError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
