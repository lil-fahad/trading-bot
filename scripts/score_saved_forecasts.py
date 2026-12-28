"""Score forecasts another run already saved, after trading costs. No orders, no broker, no network.

Reads the ``test-forecasts.csv`` written by ``sahm_api.forecasting.train``
(fahad-sahm-personal-api PR 19) and rebuilds the price series from it.

Fixed before scoring: act on forecast gains of 0.2% or more, enter at the next
close, hold and rebalance every 5 sessions, equal weight, long only. The file
has no forecast band, so the live runner's confidence filter cannot be applied.
Other thresholds and start days are reported as sensitivity checks, not options
to pick from: this period must not be used for tuning.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from sim_portfolio import PriceBar, SimPortfolioError
from sim_portfolio.comparison import (
    Forecast,
    Rule,
    excess_interval,
    group_bars,
    performance,
    qualifies,
    score,
    to_signals,
)

STEPS = 5
PRIMARY = Rule("gain_0.2%", 0.0, 0.002)
SENSITIVITY = (Rule("any_gain", 0.0, 1e-12), Rule("gain_0.7%", 0.0, 0.007))
COSTS = {"no costs": (0, 0), "6 bps per side": (1, 5), "12 bps per side": (2, 10)}


def load(path: Path):
    """Return price bars and ``{model: [Forecast]}`` for the 5-session horizon."""

    closes: dict[tuple[str, date], str] = {}
    forecasts: dict[str, list[Forecast]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            for day, value in ((row["origin_date"], row["last"]), (row["target_date"], row["actual"])):
                key = (row["symbol"], date.fromisoformat(day))
                if closes.setdefault(key, value) != value:
                    raise SimPortfolioError(f"{key[0]} has two closes for {day}.")
            if int(row["horizon"]) == STEPS:
                forecasts.setdefault(row["model"], []).append(
                    Forecast(row["symbol"], date.fromisoformat(row["origin_date"]), float(row["forecast_return"]), 1.0)
                )
    bars = [PriceBar(day, Decimal(value), symbol) for (symbol, day), value in sorted(closes.items())]
    return bars, forecasts


def build_report(bars, by_model) -> dict:
    grouped = group_bars(bars)
    days = [bar.date for bar in next(iter(grouped.values()))]
    expected = {(symbol, day) for symbol in grouped for day in days[:-STEPS]}
    for model, items in by_model.items():
        if len(items) != len(expected) or {(item.symbol, item.as_of) for item in items} != expected:
            raise SimPortfolioError(f"{model} does not forecast every symbol on every date.")
    by_model = {**by_model, "always_long": [Forecast(symbol, day, 1.0, 1.0) for symbol, day in sorted(expected)]}

    def run(model, rule=PRIMARY, offset=0, costs=(1, 5)):
        origins = set(days[offset:-STEPS:STEPS])
        chosen = [item for item in by_model[model] if item.as_of in origins]
        return score(bars, to_signals(chosen, rule, horizon=STEPS, source=model), start=days[0], end=days[-1],
                     fee_bps=Decimal(costs[0]), slippage_bps=Decimal(costs[1]))

    passive = run("always_long")
    models = {}
    for model in by_model:
        main = passive if model == "always_long" else run(model)
        versus_hold = excess_interval(main.returns, main.benchmark, equal_volatility=True)
        versus_long = None if model == "always_long" else excess_interval(main.returns, passive.returns, equal_volatility=True)
        baseline = model in ("naive", "always_long")
        starts = [run(model, offset=offset).summary["total_return"] for offset in range(STEPS)]
        models[model] = {
            "is_baseline": baseline,
            "result": main.summary,
            "return_by_cost": {label: run(model, costs=case).summary["total_return"] for label, case in COSTS.items()},
            "return_by_start_day": starts,
            "return_by_threshold": {rule.name: run(model, rule).summary["total_return"] for rule in (PRIMARY, *SENSITIVITY)},
            "excess_vs_buy_and_hold_equal_volatility": versus_hold,
            "excess_vs_always_long_equal_volatility": versus_long,
            "qualifies_for_paper_trading": not baseline and qualifies(main.summary, versus_hold, versus_long),
        }
    return {
        "disclaimer": "Historical simulation only. No broker connection or orders. Not financial advice.",
        "start": days[0].isoformat(),
        "end": days[-1].isoformat(),
        "sessions": len(days),
        "symbols": sorted(grouped),
        "buy_and_hold": performance(passive.benchmark),
        "models": models,
        "qualified": [model for model, row in models.items() if row["qualifies_for_paper_trading"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Costed scoring of saved forecasts; no live trading.")
    parser.add_argument("forecasts", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/saved-forecast-score.json"))
    args = parser.parse_args()
    report = {"input_sha256": hashlib.sha256(args.forecasts.read_bytes()).hexdigest(), **build_report(*load(args.forecasts))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
