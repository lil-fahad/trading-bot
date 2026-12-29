"""Finance-native Chronos vs supervised models on a frozen post-2023 holdout.

All model inputs are daily excess returns or causal price features. No orders,
broker integrations, or production model routing are present in this script.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import date
from pathlib import Path

import numpy as np

from pretrained_forecast.us_data import fetch_us_daily
from research_models.ensemble import model_factories
from research_models.panel import feature_vector
from pretrained_finance.chronos_adapter import ChronosReturnPredictor
from pretrained_finance.benchmark import date_cluster_bootstrap
from pretrained_finance.evaluation import direction_metrics
from pretrained_finance.risk_free import fetch_risk_free

SYMBOLS = (
    "AAPL", "AMD", "AMZN", "AVGO", "COST", "CRM", "DIA", "GLD",
    "GOOGL", "INTC", "IWM", "JPM", "META", "MSFT", "NFLX", "NVDA",
    "ORCL", "QQQ", "SPY", "TLT", "TSLA", "UNH", "WMT", "XOM",
)
HOLDOUT_START = date(2024, 1, 1)



def _aligned_rf(dates: list[str], observations: dict[str, float]) -> list[float]:
    keys = sorted(observations)
    output = []
    cursor = 0
    latest = None
    for day in dates:
        while cursor < len(keys) and keys[cursor] <= day:
            latest = observations[keys[cursor]]
            cursor += 1
        if latest is None:
            raise ValueError(f"No prior risk-free observation available for {day}.")
        output.append(latest)
    return output


def _total_daily_returns(closes: list[float], dividends: list[float]) -> list[float]:
    return [(closes[i] + dividends[i]) / closes[i - 1] - 1.0 for i in range(1, len(closes))]


def _compound(values: list[float]) -> float:
    factor = 1.0
    for value in values:
        factor *= 1.0 + value
    return factor - 1.0


def _metrics(actual: list[float], predicted: list[float]) -> dict:
    errors = [p - y for y, p in zip(actual, predicted)]
    return {
        "n": len(actual),
        "mae": sum(abs(x) for x in errors) / len(errors),
        "rmse": math.sqrt(sum(x * x for x in errors) / len(errors)),
        **direction_metrics(actual, predicted),
        "mean_actual_excess_return": sum(actual) / len(actual),
        "mean_predicted_excess_return": sum(predicted) / len(predicted),
    }


def run(symbols: list[str], *, start: date, end: date, cache_dir: Path, output: Path) -> dict:
    from sim_portfolio.market import nyse_sessions

    raw: dict[str, dict] = {}
    failures = []
    for symbol in symbols:
        try:
            rows = fetch_us_daily(symbol, source="yfinance", start=start, end=end)
            rows = sorted(rows, key=lambda row: row["date"])
            dates = [row["date"] for row in rows]
            actual_dates = [date.fromisoformat(x) for x in dates]
            if len(dates) < 800 or actual_dates != nyse_sessions(actual_dates[0], actual_dates[-1]):
                raise ValueError("insufficient history or missing NYSE sessions")
            raw[symbol] = {
                "dates": dates,
                "closes": [float(row["close"]) for row in rows],
                "volumes": [None if row.get("volume") in (None, "") else float(row["volume"]) for row in rows],
                "dividends": [float(row.get("dividend") or 0.0) for row in rows],
            }
            print(f"validated {symbol}: {len(rows)} sessions", flush=True)
        except Exception as exc:
            failures.append({"symbol": symbol, "error": f"{type(exc).__name__}: {exc}"[:250]})
            print(f"SKIP {symbol}: {failures[-1]['error']}", flush=True)
    if len(raw) < min(12, len(symbols)) or "SPY" not in raw:
        raise RuntimeError(f"Only {len(raw)} symbols validated; SPY and at least 12 are required.")

    rf_obs = fetch_risk_free(start, end)
    series = {}
    for symbol, item in raw.items():
        dates = item["dates"]
        rf = _aligned_rf(dates, rf_obs)
        total = _total_daily_returns(item["closes"], item["dividends"])[0:]
        # Daily total return at date[i] is close[i]+dividend[i] over close[i-1].
        excess = [(1.0 + total[i - 1]) / (1.0 + rf[i]) - 1.0 for i in range(1, len(dates))]
        series[symbol] = {**item, "rf": rf, "daily_total": total, "daily_excess": excess}

    spy_by_date = dict(zip(series["SPY"]["dates"], series["SPY"]["closes"]))
    train_x, train_y, train_symbols = [], [], []
    test_rows = {symbol: [] for symbol in series}
    for symbol, item in series.items():
        dates, closes, volumes = item["dates"], item["closes"], item["volumes"]
        dividends, rf, excess = item["dividends"], item["rf"], item["daily_excess"]
        market = [spy_by_date[d] for d in dates]
        # Train origins are non-overlapping 5-session observations, fully labelled by 2023.
        for origin in range(60, len(dates) - 5, 5):
            if date.fromisoformat(dates[origin + 5]) >= HOLDOUT_START:
                continue
            x = feature_vector(closes[:origin + 1], volumes[:origin + 1], market[:origin + 1])
            target = _compound(excess[origin:origin + 5])
            train_x.append(list(x)); train_y.append(target); train_symbols.append(symbol)
        # Test origins start in 2024, with 2011-2023 data available as context.
        first = next((i for i, day in enumerate(dates) if date.fromisoformat(day) >= HOLDOUT_START), None)
        if first is None:
            continue
        origin = max(first, 60)
        while origin + 5 < len(dates):
            x = feature_vector(closes[:origin + 1], volumes[:origin + 1], market[:origin + 1])
            actual = _compound(excess[origin:origin + 5])
            context = excess[:origin]
            test_rows[symbol].append((origin, x, context[-512:], actual))
            origin += 5

    if len(train_x) < 1000:
        raise RuntimeError(f"Insufficient pre-2024 training samples: {len(train_x)}")
    counts = {symbol: train_symbols.count(symbol) for symbol in set(train_symbols)}
    sample_weights = np.asarray([1.0 / counts[symbol] for symbol in train_symbols], dtype=float)
    sample_weights *= len(sample_weights) / sample_weights.sum()
    x_train = np.asarray(train_x, dtype=float)
    y_train = np.asarray(train_y, dtype=float)

    factories = model_factories(seed=42)
    supervised = {}
    for name in ("xgboost", "lightgbm"):
        _, reg_factory = factories[name]
        model = reg_factory()
        model.fit(x_train, y_train, sample_weight=sample_weights)
        supervised[name] = model
    print(f"Trained XGBoost and LightGBM on {len(train_x):,} pre-2024 samples.", flush=True)

    chronos = ChronosReturnPredictor(
        "fintext-chronos-small-us-2023",
        cache_dir=cache_dir,
        device="cpu",
        local_files_only=False,
    )
    # Resolve and persist the immutable Hub revision before inference.
    revision = chronos.revision
    print(f"Resolved immutable FinText model revision: {revision}", flush=True)
    predictions = {name: [] for name in ("fintext_chronos_small", "xgboost", "lightgbm", "zero_excess")}
    per_symbol = {}
    forecast_rows = []
    flat_rows = [
        (symbol, origin, x, context, actual)
        for symbol, rows in test_rows.items()
        for origin, x, context, actual in rows
    ]
    # Chronos accepts a [batch, context] tensor; batch the full holdout to avoid
    # thousands of tiny CPU inference calls on the 24-symbol universe.
    def _log_inference_progress(completed: int, total: int) -> None:
        if completed % 100 == 0 or completed == total:
            print(f"FinText inference progress: {completed:,}/{total:,} forecasts.", flush=True)

    print(f"Starting FinText inference for {len(flat_rows):,} five-session forecasts (batch size 4, 50 samples).", flush=True)
    chronos_paths = chronos.predict_many(
        [row[3] for row in flat_rows], 5, batch_size=4, num_samples=50,
        progress_callback=_log_inference_progress,
    )
    print(f"FinText inference completed for {len(chronos_paths):,} forecasts.", flush=True)
    by_symbol = {symbol: [] for symbol in series}
    for (symbol, origin, x, context, actual), pred_path in zip(flat_rows, chronos_paths):
        pred_chronos = _compound(pred_path)
        preds = {
            "fintext_chronos_small": pred_chronos,
            "xgboost": float(supervised["xgboost"].predict(np.asarray([x]))[0]),
            "lightgbm": float(supervised["lightgbm"].predict(np.asarray([x]))[0]),
            "zero_excess": 0.0,
        }
        predictions["fintext_chronos_small"].append(pred_chronos)
        predictions["xgboost"].append(preds["xgboost"])
        predictions["lightgbm"].append(preds["lightgbm"])
        predictions["zero_excess"].append(0.0)
        by_symbol[symbol].append((origin, actual, preds))
        forecast_rows.append({
            "symbol": symbol, "origin_date": series[symbol]["dates"][origin],
            "horizon_end": series[symbol]["dates"][origin + 5],
            "actual_excess_return": actual, **preds,
        })
    for symbol, rows in by_symbol.items():
        if not rows:
            continue
        symbol_actual = [row[1] for row in rows]
        per_symbol[symbol] = {
            name: _metrics(symbol_actual, [row[2][name] for row in rows])
            for name in predictions
        }

    actual_all = [row["actual_excess_return"] for row in forecast_rows]
    report = {
        "protocol": "2024+ untouched holdout; five-session non-overlapping origins; daily excess returns",
        "model": "FinText/Chronos_Small_2023_US",
        "model_revision": revision,
        "training_cutoff": "2023-12-31",
        "holdout_start": "2024-01-01",
        "symbols_requested": symbols,
        "symbols_evaluated": sorted(per_symbol),
        "training_samples": len(train_x),
        "holdout_forecasts": len(forecast_rows),
        "risk_free_proxy": "Yahoo Finance ^IRX annualized 13-week T-bill yield converted to an effective daily rate; prior-observation forward-fill",
        "metrics": {name: _metrics(actual_all, values) for name, values in predictions.items()},
        "date_cluster_bootstrap": date_cluster_bootstrap(
            forecast_rows, list(predictions), baseline_name="zero_excess", n_bootstrap=1000, seed=42
        ),
        "per_symbol": per_symbol,
        "data_failures": failures,
        "limitations": [
            "The ^IRX conversion is a transparent daily risk-free proxy, not an exact Treasury bill total-return index.",
            "The present-day 24-symbol universe has survivorship/selection bias.",
            "Forecast metrics are not portfolio returns; no signal threshold, execution, capacity, or portfolio sizing is inferred.",
            "Chronos median forecasts are evaluated as point forecasts; distribution calibration is not claimed.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "forecasts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(forecast_rows[0]))
        writer.writeheader(); writer.writerows(forecast_rows)
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# Finance-native TSFM benchmark",
        "",
        report["protocol"],
        f"- Immutable FinText revision: `{revision}`",
        f"- Training samples: {len(train_x):,}",
        f"- Holdout forecasts: {len(forecast_rows):,}",
        "",
        "| Model | N | MAE | RMSE | Direction accuracy* | Balanced accuracy | Direction coverage | Always up | Always down |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metric in report["metrics"].items():
        direction = "n/a" if metric["direction_accuracy"] is None else f"{metric['direction_accuracy']:.4f}"
        balanced = "n/a" if metric["balanced_direction_accuracy"] is None else f"{metric['balanced_direction_accuracy']:.4f}"
        lines.append(
            f"| {name} | {metric['n']} | {metric['mae']:.6f} | {metric['rmse']:.6f} "
            f"| {direction} | {balanced} | {metric['directional_coverage']:.4f} "
            f"| {metric['baseline_always_positive_accuracy']:.4f} "
            f"| {metric['baseline_always_negative_accuracy']:.4f} |"
        )
    lines.extend([
        "",
        "## Date-clustered uncertainty (paired MAE improvement vs zero-excess)",
        "",
        "Positive values favor the candidate. Confidence intervals resample origin dates as clusters, preserving same-date cross-symbol dependence.",
        "",
        "| Model | MAE improvement | 95% cluster-bootstrap CI |",
        "|---|---:|---:|",
    ])
    for name, comparison in report["date_cluster_bootstrap"]["comparisons"].items():
        metric = comparison["mae_improvement_vs_baseline"]
        lines.append(f"| {name} | {metric['estimate']:.6f} | [{metric['ci_95'][0]:.6f}, {metric['ci_95'][1]:.6f}] |")
    lines.extend(["", "## Per-symbol diagnostics", "", "| Symbol | FinText MAE | XGBoost MAE | LightGBM MAE | Zero MAE |", "|---|---:|---:|---:|---:|"])
    for symbol, metrics in per_symbol.items():
        lines.append(f"| {symbol} | {metrics['fintext_chronos_small']['mae']:.6f} | {metrics['xgboost']['mae']:.6f} | {metrics['lightgbm']['mae']:.6f} | {metrics['zero_excess']['mae']:.6f} |")
    lines.extend(["", "## Limitations", *[f"- {item}" for item in report["limitations"]], ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--start", default="2011-01-01")
    parser.add_argument("--end", default=date.today().isoformat())
    parser.add_argument("--cache-dir", type=Path, default=Path("models/pretrained/finance"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/fintext-benchmark"))
    args = parser.parse_args()
    report = run(args.symbols, start=date.fromisoformat(args.start), end=date.fromisoformat(args.end),
                 cache_dir=args.cache_dir, output=args.output)
    print(json.dumps(report["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
