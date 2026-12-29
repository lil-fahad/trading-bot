"""Ask whether the PR 24 ensemble's held-out result depends on start day or luck. No orders.

Exploratory: written after seeing the first held-out score, so it can weaken
that result but cannot turn it into a pass. Uses the outputs of
``research_models.train`` and ``compare_models_after_costs.py``.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import random
import statistics
import sys
from datetime import date
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.compare_models_after_costs import FEE_BPS, HOLDOUT_START, HORIZON, SLIPPAGE_BPS
from sim_portfolio import load_prices_csv
from sim_portfolio.comparison import RESEARCH_RULES, Forecast, excess_interval, group_bars, performance, score, to_signals

SHUFFLES = 200
_state: dict = {}


def daily_calls(training: Path, research_src: Path, days: set[date]) -> dict[tuple[str, date], bool]:
    """The ensemble's own long rule for every symbol and session, scored in one batch."""

    sys.path.append(str(research_src))
    import joblib
    from research_models.panel import feature_vector

    bundle = joblib.load(training / "model_bundle.joblib")
    histories = {}
    for path in sorted((training / "prices").glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            histories[path.stem] = list(csv.DictReader(handle))
    market = {row["date"]: float(row["close"]) for row in histories["SPY"]}
    keys, features = [], []
    for symbol, rows in histories.items():
        for index, row in enumerate(rows):
            day = date.fromisoformat(row["date"])
            if day in days:
                window = rows[max(0, index - 399): index + 1]
                keys.append((symbol, day))
                features.append(list(feature_vector(
                    [float(item["close"]) for item in window],
                    [float(item["volume"]) if item["volume"] else None for item in window],
                    [market[item["date"]] for item in window],
                )))
    models = bundle["models"].items()
    up = sum(bundle["classifier_weights"][name] * pair["classifier"].predict_proba(features)[:, 1] for name, pair in models)
    gain = sum(bundle["regressor_weights"][name] * pair["regressor"].predict(features) for name, pair in models)
    return {key: bool(up[index] >= 0.55 and gain[index] > 0) for index, key in enumerate(keys)}


def score_start(calls, start_day: int):
    origins = set(_state["days"][start_day::HORIZON])
    forecasts = [Forecast(symbol, day, 1.0, 1.0) for (symbol, day), is_long in calls.items() if is_long and day in origins]
    return score(_state["bars"], to_signals(forecasts, RESEARCH_RULES[0], horizon=HORIZON, source="research_ensemble"),
                 start=_state["days"][0], end=_state["days"][-1], fee_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS)


def average_of_starts(calls) -> list[float]:
    return [statistics.fmean(values) for values in zip(*(score_start(calls, offset).returns for offset in range(HORIZON)))]


def shuffled_sharpe(seed: int) -> float:
    """Move whole weeks of calls to other weeks: same calls and turnover, no timing information."""

    days = _state["days"]
    weeks = [days[index:index + HORIZON] for index in range(0, len(days) - len(days) % HORIZON, HORIZON)]
    mixed = weeks[:]
    random.Random(seed).shuffle(mixed)
    moved = {day: source for week, other in zip(weeks, mixed) for day, source in zip(week, other)}
    calls = {(symbol, day): _state["calls"][symbol, source] for day, source in moved.items() for symbol in _state["symbols"]}
    return performance(average_of_starts(calls))["sharpe"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Stress test of the ensemble backtest; no live trading.")
    parser.add_argument("--research-src", type=Path, required=True, help="checkout of trading-bot PR 24")
    parser.add_argument("--training-output", type=Path, required=True)
    parser.add_argument("--comparison-output", type=Path, required=True)
    args = parser.parse_args()
    bars = [bar for path in sorted((args.comparison_output / "prices").glob("*.csv"))
            for bar in load_prices_csv(path) if bar.date >= HOLDOUT_START]
    grouped = group_bars(bars)
    days = [bar.date for bar in next(iter(grouped.values()))]
    calls = daily_calls(args.training_output, args.research_src, set(days))
    _state.update(bars=bars, days=days, symbols=sorted(grouped), calls=calls)

    starts = [score_start(calls, offset) for offset in range(HORIZON)]
    hold = starts[0].benchmark
    average = average_of_starts(calls)
    passive = average_of_starts({key: True for key in calls})
    with multiprocessing.get_context("fork").Pool() as pool:
        shuffled = pool.map(shuffled_sharpe, range(SHUFFLES))
    result = performance(average)
    report = {
        "disclaimer": "Exploratory historical simulation. No broker connection or orders.",
        "by_start_day": [item.summary for item in starts],
        "average_of_start_days": result,
        "buy_and_hold": performance(hold),
        "always_long_average": performance(passive),
        "excess_vs_buy_and_hold_equal_volatility": excess_interval(average, hold, equal_volatility=True),
        "excess_vs_always_long_equal_volatility": excess_interval(average, passive, equal_volatility=True),
        "shuffles": SHUFFLES,
        "shuffled_mean_sharpe": round(statistics.fmean(shuffled), 4),
        "shuffles_at_least_as_good": sum(value >= result["sharpe"] for value in shuffled),
    }
    text = json.dumps(report, indent=2)
    (args.comparison_output / "ensemble-stress-test.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
