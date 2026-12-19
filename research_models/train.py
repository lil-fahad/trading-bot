"""Download a broad daily US-equity panel and train a leakage-aware model ensemble.

Research only: this script creates model artifacts and metrics. It has no broker
client, does not submit orders, and never changes runtime model selection.
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import hashlib
import json
import math
from pathlib import Path

from .ensemble import fit_research_ensemble
from .panel import build_symbol_samples


DEFAULT_SYMBOLS = (
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO",
    "AMD", "JPM", "XOM", "UNH", "COST", "WMT", "NFLX", "ORCL",
    "CRM", "INTC", "SPY", "QQQ", "IWM", "DIA", "TLT", "GLD",
)


def _float_or_none(value):
    if value in (None, ""):
        return None
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError("volume must be finite and non-negative")
    return parsed


def download_panel(symbols, start: date, end_exclusive: date, source: str, output: Path):
    """Fetch a validated panel, then add aligned SPY market context to every ticker."""
    from pretrained_forecast.us_data import fetch_us_daily, write_bars_csv
    from sim_portfolio.market import nyse_sessions

    raw_series = {}
    manifest = []
    failures = []
    for raw_symbol in symbols:
        symbol = str(raw_symbol).strip().upper()
        if not symbol or not symbol.replace(".", "").isalnum():
            raise ValueError(f"Invalid ticker: {raw_symbol!r}")
        try:
            rows = fetch_us_daily(symbol, source=source, start=start, end=end_exclusive)
            rows = sorted(
                (row for row in rows if start.isoformat() <= row["date"] < end_exclusive.isoformat()),
                key=lambda row: row["date"],
            )
            dates = [str(row["date"]) for row in rows]
            if len(dates) < 800:
                raise ValueError(f"only {len(dates)} daily bars; at least 800 are required")
            if any(left >= right for left, right in zip(dates, dates[1:])):
                raise ValueError("daily dates are duplicated or not strictly increasing")
            actual_dates = [date.fromisoformat(item) for item in dates]
            expected = nyse_sessions(actual_dates[0], actual_dates[-1])
            if actual_dates != expected:
                missing = sorted(set(expected) - set(actual_dates))
                raise ValueError(
                    f"market history has {len(missing)} missing NYSE sessions "
                    f"(first missing: {missing[0] if missing else 'n/a'})"
                )
            closes = [float(row["close"]) for row in rows]
            volumes = [_float_or_none(row.get("volume")) for row in rows]
            dividends = [float(row.get("dividend") or 0.0) for row in rows]
            if any(not math.isfinite(value) or value <= 0 for value in closes):
                raise ValueError("close prices must be finite and positive")
            if any(not math.isfinite(value) or value < 0 for value in dividends):
                raise ValueError("dividends must be finite and non-negative")
            raw_path = output / "prices" / f"{symbol}.csv"
            write_bars_csv(raw_path, rows)
            data_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            raw_series[symbol] = {
                "dates": dates, "closes": closes, "volumes": volumes, "dividends": dividends,
            }
            manifest.append({
                "symbol": symbol,
                "first_session": dates[0],
                "last_session": dates[-1],
                "daily_bars": len(rows),
                "supervised_samples": 0,
                "missing_nyse_sessions": 0,
                "sha256": data_hash,
            })
            print(f"{symbol}: {len(rows)} validated daily bars", flush=True)
        except Exception as exc:
            failures.append({"symbol": symbol, "reason": f"{type(exc).__name__}: {exc}"[:300]})
            print(f"SKIP {symbol}: {failures[-1]['reason']}", flush=True)

    if len(manifest) < min(12, len(symbols)):
        raise RuntimeError(
            f"Only {len(manifest)} of {len(symbols)} symbols passed data validation; "
            "at least 12 validated symbols are required."
        )
    if "SPY" not in raw_series:
        raise RuntimeError("SPY is required as the market-context benchmark for this training protocol.")

    benchmark = raw_series["SPY"]
    benchmark_by_date = dict(zip(benchmark["dates"], benchmark["closes"]))
    all_samples = []
    for item in manifest:
        symbol = item["symbol"]
        series = raw_series[symbol]
        try:
            benchmark_closes = [benchmark_by_date[day] for day in series["dates"]]
            symbol_samples = build_symbol_samples(
                symbol,
                series["dates"],
                series["closes"],
                series["volumes"],
                dividends=series["dividends"],
                market_closes=benchmark_closes,
                horizon=5,
                min_context=60,
            )
            item["supervised_samples"] = len(symbol_samples)
            all_samples.extend(symbol_samples)
            print(f"{symbol}: {len(symbol_samples)} samples with SPY context", flush=True)
        except Exception as exc:
            failures.append({"symbol": symbol, "reason": f"{type(exc).__name__}: {exc}"[:300]})
            print(f"SKIP {symbol} sample generation: {failures[-1]['reason']}", flush=True)

    manifest = [item for item in manifest if item["supervised_samples"] > 0]
    if len(manifest) < min(12, len(symbols)) or not all_samples:
        raise RuntimeError("Too few symbols remained after market-context feature generation.")
    return all_samples, manifest, failures

def render_report(report: dict) -> str:
    lines = [
        "# Multi-model research training",
        "",
        report["disclaimer"],
        "",
        f"- Data source: {report['data_source']}",
        f"- Requested lookback: {report['years']} years",
        f"- Forecast horizon: {report['horizon_sessions']} NYSE sessions",
        f"- Validated symbols: {len(report['data']['symbols'])}",
        f"- Total panel samples: {report['data']['total_samples']:,}",
        f"- Train / validation / untouched test: {report['metrics']['split']['train_samples']:,} / "
        f"{report['metrics']['split']['validation_samples']:,} / "
        f"{report['metrics']['split']['test_samples']:,}",
        "",
        "## Untouched test-set ensemble",
        "",
        "| Metric | Ensemble | Baseline |",
        "|---|---:|---:|",
        "| Direction accuracy | "
        f"{report['metrics']['test']['ensemble']['classification']['accuracy']:.4f} | "
        f"{report['metrics']['test']['baselines']['training_base_rate']['accuracy']:.4f} |",
        "| Balanced accuracy | "
        f"{report['metrics']['test']['ensemble']['classification']['balanced_accuracy']:.4f} | "
        f"{report['metrics']['test']['baselines']['training_base_rate']['balanced_accuracy']:.4f} |",
        "| ROC AUC (higher is better) | "
        f"{report['metrics']['test']['ensemble']['classification']['roc_auc']:.4f} | "
        f"{report['metrics']['test']['baselines']['training_base_rate']['roc_auc']:.4f} |",
        "| Brier score (lower is better) | "
        f"{report['metrics']['test']['ensemble']['classification']['brier']:.4f} | "
        f"{report['metrics']['test']['baselines']['training_base_rate']['brier']:.4f} |",
        "| Return MAE (lower is better) | "
        f"{report['metrics']['test']['ensemble']['regression']['mae']:.6f} | "
        f"{report['metrics']['test']['baselines']['zero_return']['mae']:.6f} |",
        "| Return RMSE (lower is better) | "
        f"{report['metrics']['test']['ensemble']['regression']['rmse']:.6f} | "
        f"{report['metrics']['test']['baselines']['zero_return']['rmse']:.6f} |",
        "",
        "## Individual model families",
        "",
        "| Model | Direction accuracy | Balanced accuracy | ROC AUC | Brier | Return MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in report["metrics"]["test"]["individual_models"].items():
        lines.append(
            f"| {name} | {metrics['classification']['accuracy']:.4f} | "
            f"{metrics['classification']['balanced_accuracy']:.4f} | "
            f"{metrics['classification']['roc_auc']:.4f} | "
            f"{metrics['classification']['brier']:.4f} | {metrics['regression']['mae']:.6f} |"
        )
    lines.extend([
        "",
        "## Selective long-signal diagnostics",
        "",
        "| Probability threshold | Coverage (two-sided) | Direction accuracy | Long signals | Long hit rate | Mean net long return |",
        "|---:|---:|---:|---:|---:|---:|",
        *[
            f"| {threshold} | {values['coverage']:.3f} | "
            f"{'' if values['direction_accuracy'] is None else f'{values[\'direction_accuracy\']:.4f}'} | "
            f"{values['long_signals']} | "
            f"{'' if values['long_hit_rate'] is None else f'{values[\'long_hit_rate\']:.4f}'} | "
            f"{'' if values['long_mean_net_return_after_12bps_round_trip'] is None else f'{values[\'long_mean_net_return_after_12bps_round_trip\']:.5f}'} |"
            for threshold, values in report["metrics"]["test"]["selective_signals"].items()
        ],
        "",
        "## Validation-selected blend weights",
        "",
        json.dumps(report["metrics"]["ensemble_weights"], indent=2, sort_keys=True),
        "",
        "## Data quality and limitations",
        "",
        "- Forward labels include cash dividends; Yahoo closes are split-adjusted.",
        "- SPY market-regime and relative-strength features are aligned by session date and use only history available at the signal date.",
        "- Global chronological split; forward labels crossing train/validation or validation/test boundaries are purged.",
        "- Model weights and blend weights are fitted/selected without using the final test labels.",
        "- Selective long-signal diagnostics deduct 12 bps round-trip costs; they are still not a full portfolio simulation.",
        "- Universe is a present-day liquid-symbol list, so survivorship and selection bias remain.",
        "- Daily price data do not include point-in-time fundamentals, intraday order-book data, or historical options chains.",
        "- Test metrics are forecast diagnostics, not a costed portfolio return or a guarantee of future accuracy.",
        "",
        "## Download failures",
        "",
    ])
    if report["data"]["failures"]:
        lines.extend(f"- {item['symbol']}: {item['reason']}" for item in report["data"]["failures"])
    else:
        lines.append("None.")
    lines.append("")
    return "\n".join(lines)


def run_training(
    symbols=DEFAULT_SYMBOLS,
    *,
    years: int = 10,
    horizon: int = 5,
    source: str = "yfinance",
    output: Path = Path("artifacts/research-model-training"),
    seed: int = 42,
) -> dict:
    if not 5 <= years <= 20:
        raise ValueError("years must be between 5 and 20")
    if horizon != 5:
        raise ValueError("the current feature/label training protocol is validated for a 5-session horizon")
    if source not in {"yfinance", "yahoo_browser"}:
        raise ValueError("source must be yfinance or yahoo_browser")
    tickers = tuple(dict.fromkeys(str(item).strip().upper() for item in symbols))
    if len(tickers) < 12:
        raise ValueError("at least 12 distinct symbols are required")
    if "SPY" not in tickers:
        raise ValueError("SPY must be included as the market-context benchmark")
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    end_exclusive = date.today()
    start = end_exclusive - timedelta(days=years * 365 + 5)
    samples, data_manifest, failures = download_panel(tickers, start, end_exclusive, source, destination)
    bundle, metrics = fit_research_ensemble(samples, seed=seed, horizon_sessions=horizon, market_context_symbol="SPY")

    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("Install requirements-research.txt to save the trained model bundle") from exc
    bundle_path = destination / "model_bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)

    report = {
        "format": "multi-model-research-training-v1",
        "disclaimer": (
            "Research-only historical training. No broker connection or orders. "
            "Untouched test results are diagnostics, not evidence of future profitability."
        ),
        "data_source": source,
        "years": years,
        "requested_start": start.isoformat(),
        "end_exclusive": end_exclusive.isoformat(),
        "horizon_sessions": horizon,
        "target": "five-session forward total return including cash dividends",
        "market_context_symbol": "SPY",
        "models": sorted(bundle["models"]),
        "features": bundle["feature_names"],
        "data": {
            "symbols": data_manifest,
            "failures": failures,
            "total_samples": len(samples),
            "total_daily_bars": sum(item["daily_bars"] for item in data_manifest),
            "dataset_sha256": hashlib.sha256(
                "".join(item["sha256"] for item in data_manifest).encode("ascii")
            ).hexdigest(),
        },
        "metrics": metrics,
        "artifact": {
            "file": bundle_path.name,
            "bytes": bundle_path.stat().st_size,
            "sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
        },
        "limitations": [
            "Present-day symbol universe has survivorship and selection bias.",
            "Forecast metrics are not a costed strategy backtest.",
            "No point-in-time fundamentals, intraday order-book data, or historical options chains.",
        ],
    }
    (destination / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (destination / "training_report.md").write_text(render_report(report), encoding="utf-8")
    (destination / "data_manifest.json").write_text(
        json.dumps(report["data"], indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a leakage-aware multi-model research ensemble; no trading.")
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--years", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--source", choices=("yfinance", "yahoo_browser"), default="yfinance")
    parser.add_argument("--output", type=Path, default=Path("artifacts/research-model-training"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = run_training(
        args.symbols, years=args.years, horizon=args.horizon,
        source=args.source, output=args.output, seed=args.seed,
    )
    print(json.dumps({
        "symbols": len(report["data"]["symbols"]),
        "daily_bars": report["data"]["total_daily_bars"],
        "samples": report["data"]["total_samples"],
        "models": report["models"],
        "artifact": report["artifact"],
        "test_metrics": report["metrics"]["test"]["ensemble"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
