"""Write PR 24 ensemble forecasts in the format compare_models_after_costs.py reads. No orders.

The bundle must have been trained by ``research_models.train`` from trading-bot
PR 24. Only dates in the bundle's untouched test period are fair to score.
Load only bundles you trained yourself: joblib files can run code when opened.
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import date
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.compare_models_after_costs import EVERY, HOLDOUT_START, VALIDATION_START, save_forecasts
from sim_portfolio.comparison import Forecast


def read_history(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description="Export PR 24 ensemble forecasts; no live trading.")
    parser.add_argument("--research-src", type=Path, required=True, help="checkout of trading-bot PR 24")
    parser.add_argument("--training-output", type=Path, required=True, help="output directory of research_models.train")
    parser.add_argument("--comparison-output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.append(str(args.research_src))
    import joblib
    from research_models.ensemble import predict_from_bundle

    bundle = joblib.load(args.training_output / "model_bundle.joblib")
    if date.fromisoformat(bundle["test_start"]) > HOLDOUT_START:
        raise SystemExit(f"The bundle's test period starts {bundle['test_start']}, after {HOLDOUT_START}: not held out.")
    for pair in bundle["models"].values():
        for model in pair.values():
            if "n_jobs" in model.get_params():
                model.set_params(n_jobs=1)  # one row at a time: thread start-up costs more than it saves
    prices = args.training_output / "prices"
    market = {row["date"]: float(row["close"]) for row in read_history(prices / "SPY.csv")}
    forecasts = []
    for path in sorted(prices.glob("*.csv")):
        rows = read_history(path)
        # Features look back at most 60 sessions, apart from exponential averages that have converged by 400.
        first = next(index for index, row in enumerate(rows) if row["date"] >= VALIDATION_START.isoformat())
        for index in range(first, len(rows), EVERY):
            window = rows[max(0, index - 399): index + 1]
            result = predict_from_bundle(
                bundle,
                [float(row["close"]) for row in window],
                [float(row["volume"]) if row["volume"] else None for row in window],
                [market[row["date"]] for row in window],
            )
            # The ensemble's own rule: long at 55% probability of a rise and a positive expected return.
            is_long = result["direction"] == "up"
            forecasts.append(Forecast(path.stem, date.fromisoformat(rows[index]["date"]),
                                      result["expected_return"], result["confidence"] if is_long else 0.0))
    save_forecasts(args.comparison_output / "forecasts" / "research_ensemble.csv", forecasts)
    print(f"{len(forecasts)} forecasts; test period starts {bundle['test_start']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
