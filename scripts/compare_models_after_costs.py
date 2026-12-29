"""Score forecast models after trading costs on a held-out period. No orders, no broker.

Example:
    python scripts/compare_models_after_costs.py --sahm-src ../fahad-sahm-personal-api/src

The protocol is fixed below so it cannot drift towards a flattering answer: the
signal rule is chosen on VALIDATION only, and HOLDOUT is scored once with it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one process per symbol; nested threads only slow it down

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from pretrained_forecast.us_data import fetch_us_daily, write_bars_csv
from scripts.run_real_market_backtest import validate_session_coverage
from sim_portfolio import load_prices_csv
from sim_portfolio.comparison import (
    BASELINES,
    RESEARCH_RULES,
    RULES,
    Forecast,
    Prediction,
    choose_rule,
    collect_forecasts,
    excess_interval,
    failed_count,
    group_bars,
    performance,
    qualifies,
    score,
    to_signals,
)

HISTORY_START = date(2020, 6, 1)  # leaves 500+ sessions of context before validation
VALIDATION_START = date(2023, 1, 1)
VALIDATION_END = date(2024, 12, 31)
HOLDOUT_START = date(2025, 1, 1)
HORIZON = 5
EVERY = 5
FEE_BPS = Decimal("1")
SLIPPAGE_BPS = Decimal("5")
COST_CASES = {"no costs": (0, 0), "6 bps per side": (1, 5), "12 bps per side": (2, 10)}

SYMBOLS = (
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD", "JPM", "XOM", "UNH",
    "COST", "WMT", "NFLX", "ORCL", "CRM", "INTC", "SPY", "QQQ", "IWM", "DIA", "TLT", "GLD",
)
SAHM_MODELS = {"arima": "arima", "random_forest": "rf", "xgboost": "xgb"}
RESEARCH_MODEL = "research_ensemble"  # written by scripts/export_research_forecasts.py
PRETRAINED_MODELS = ("chronos-bolt-tiny", "timesfm-2.5")


def sahm_predictor(key: str):
    """Models from fahad-sahm-personal-api PR 9.

    Fits the model on the closes directly. PR 9's ``prepare_prices`` is skipped:
    it can drop or insert sessions and rescales every price after a move above
    about 15%, and these closes are already checked against the NYSE calendar.
    """

    from sahm_api.errors import SahmAPIError
    from sahm_api.forecasting import make_forecaster

    def predict(history, steps):
        try:
            body = make_forecaster(key).fit([float(bar.close) for bar in history]).predict(steps)
        except SahmAPIError as exc:
            if exc.code != "FORECAST_FAILED":
                raise RuntimeError(f"{key}: {exc.code}: {exc.message}") from None
            return None
        end = body["points"][-1]
        if not all(math.isfinite(end[name]) and end[name] > 0 for name in ("point", "lower", "upper")):
            return None  # an ARIMA fit can diverge to a price of zero or infinity
        return Prediction(body["last"], end["point"], end["lower"], end["upper"])

    return predict


def pretrained_predictor(model: str, cache_dir: Path):
    from pretrained_forecast.forecast import forecast

    def predict(history, steps):
        result = forecast([float(bar.close) for bar in history], steps, model=model,
                          cache_dir=cache_dir, device="cpu", enabled=True, local_files_only=True)
        low, _, high = result.quantiles[-1]
        return Prediction(result.last_price, result.median[-1], low, high)

    return predict


def build_predictor(model: str, cache_dir: Path):
    if model in BASELINES:
        return BASELINES[model]
    if model in SAHM_MODELS:
        return sahm_predictor(SAHM_MODELS[model])
    return pretrained_predictor(model, cache_dir)


def _forecast_symbol(job):
    model, series, cache_dir, sahm_src = job
    if sahm_src:
        sys.path.insert(0, str(sahm_src))
    return collect_forecasts(build_predictor(model, cache_dir), series,
                             start=VALIDATION_START, horizon=HORIZON, every=EVERY)


def load_or_fetch(symbols, directory: Path, end_exclusive: date, source: str):
    """Reuse saved CSVs so a rerun scores identical prices; download only what is missing."""

    bars, manifest = [], {}
    for symbol in symbols:
        path = directory / f"{symbol}.csv"
        if not path.exists():
            rows = fetch_us_daily(symbol, source, start=HISTORY_START, end=end_exclusive)
            write_bars_csv(path, sorted(rows, key=lambda row: row["date"]))
        series = load_prices_csv(path, symbol=symbol)
        validate_session_coverage(series, symbol, HISTORY_START, end_exclusive)
        manifest[symbol] = hashlib.sha256(path.read_bytes()).hexdigest()
        bars.extend(series)
    return bars, manifest


def save_forecasts(path: Path, forecasts) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["symbol", "as_of", "expected_return", "confidence"])
        for item in forecasts:
            writer.writerow([item.symbol, item.as_of.isoformat(), repr(item.expected_return), repr(item.confidence)])


def read_forecasts(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        return [Forecast(row["symbol"], date.fromisoformat(row["as_of"]), float(row["expected_return"]), float(row["confidence"]))
                for row in csv.DictReader(handle)]


def evaluate_model(job):
    model, bars, forecasts, end = job
    rules = RESEARCH_RULES if model == RESEARCH_MODEL else RULES

    def run(rule, start, stop, costs=(FEE_BPS, SLIPPAGE_BPS)):
        signals = to_signals(forecasts, rule, horizon=HORIZON, source=model)
        return score(bars, signals, start=start, end=stop,
                     fee_bps=Decimal(costs[0]), slippage_bps=Decimal(costs[1]))

    validation = {rule.name: run(rule, VALIDATION_START, VALIDATION_END).summary for rule in rules}
    chosen = choose_rule(validation)
    holdout = {rule.name: run(rule, HOLDOUT_START, end) for rule in rules}
    rule = next(item for item in rules if item.name == chosen)
    costs = {label: run(rule, HOLDOUT_START, end, case).summary["total_return"] for label, case in COST_CASES.items()}
    return model, {
        "failed_forecasts": None if model == RESEARCH_MODEL else failed_count(forecasts),
        "validation": validation,
        "chosen_rule": chosen,
        "holdout_all_rules": {name: item.summary for name, item in holdout.items()},
        "holdout": holdout[chosen].summary,
        "holdout_return_by_cost": costs,
    }, holdout[chosen].returns, holdout[chosen].benchmark


def compare(bars, forecasts_by_model, *, workers: int) -> dict:
    grouped = group_bars(bars)
    end = next(iter(grouped.values()))[-1].date
    jobs = [(model, bars, forecasts, end) for model, forecasts in forecasts_by_model.items()]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(evaluate_model, jobs))
    returns = {model: values for model, _, values, _ in results}
    hold = results[0][3]
    models = {}
    for model, row, values, _ in results:
        row["excess_vs_buy_and_hold_equal_volatility"] = excess_interval(values, hold, equal_volatility=True)
        row["excess_vs_always_long_equal_volatility"] = (
            None if model == "always_long" else excess_interval(values, returns["always_long"], equal_volatility=True)
        )
        row["is_baseline"] = model in BASELINES
        row["qualifies_for_paper_trading"] = not row["is_baseline"] and qualifies(
            row["holdout"], row["excess_vs_buy_and_hold_equal_volatility"], row["excess_vs_always_long_equal_volatility"]
        )
        models[model] = row
    return {
        "holdout_start": HOLDOUT_START.isoformat(),
        "holdout_end": end.isoformat(),
        "holdout_sessions": len(hold) + 1,
        "buy_and_hold": performance(hold),
        "models": models,
        "qualified": [model for model, row in models.items() if row["qualifies_for_paper_trading"]],
    }


def render(report: dict) -> str:
    def percent(value):
        return "n/a" if value is None else f"{value:+.1%}"

    def interval(value):
        return "n/a" if value is None else f"{value['mean']:+.1%} ({value['low']:+.1%} to {value['high']:+.1%})"

    hold = report["buy_and_hold"]
    lines = [
        "# Model comparison after trading costs", "",
        "Historical simulation only. No broker connection or orders. Not financial advice.", "",
        f"Held-out period {report['holdout_start']} to {report['holdout_end']}, "
        f"{len(report['data_sha256'])} symbols, {FEE_BPS + SLIPPAGE_BPS} bps per side.", "",
        "| Model | Rule chosen on validation | Net return | Sharpe | Max drawdown | Exposure | Trades | Excess vs buy and hold, equal volatility, per year (95%) | Qualifies |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
        f"| buy_and_hold | | {percent(hold['total_return'])} | {hold['sharpe']:.2f} | {hold['max_drawdown']:.1%} | | | | |",
    ]
    for model, row in report["models"].items():
        held = row["holdout"]
        sharpe = "n/a" if held["sharpe"] is None else f"{held['sharpe']:.2f}"
        verdict = "baseline" if row["is_baseline"] else "yes" if row["qualifies_for_paper_trading"] else "no"
        lines.append(
            f"| {model} | {row['chosen_rule']} | {percent(held['total_return'])} | {sharpe} | {held['max_drawdown']:.1%} | "
            f"{held['average_exposure']:.0%} | {held['trades']} | {interval(row['excess_vs_buy_and_hold_equal_volatility'])} | {verdict} |"
        )
    lines += ["", "Qualified for paper trading: " + (", ".join(report["qualified"]) or "none") + ".", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Costed, held-out model comparison; no live trading.")
    parser.add_argument("--models", nargs="+", default=[*SAHM_MODELS, "chronos-bolt-tiny"],
                        choices=[*SAHM_MODELS, *PRETRAINED_MODELS, RESEARCH_MODEL])
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--sahm-src", type=Path, help="src directory of fahad-sahm-personal-api with PR 9")
    parser.add_argument("--cache-dir", type=Path, default=Path("models/pretrained"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/model-comparison"))
    parser.add_argument("--source", choices=["yfinance", "stooq"], default="yfinance")
    parser.add_argument("--end-date", type=date.fromisoformat, default=date.today(), help="exclusive")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    if args.sahm_src is None and set(args.models) & set(SAHM_MODELS):
        parser.error("--sahm-src is needed for " + ", ".join(SAHM_MODELS))

    symbols = [symbol.strip().upper() for symbol in args.symbols]
    bars, manifest = load_or_fetch(symbols, args.output / "prices", args.end_date, args.source)
    grouped = group_bars(bars)
    forecasts = {}
    for model in [*BASELINES, *args.models]:
        path = args.output / "forecasts" / f"{model}.csv"
        if not path.exists():
            if model == RESEARCH_MODEL:
                parser.error("run scripts/export_research_forecasts.py first")
            print(f"Forecasting with {model}...", flush=True)
            jobs = [(model, series, args.cache_dir, args.sahm_src) for series in grouped.values()]
            with ProcessPoolExecutor(args.workers) as pool:
                save_forecasts(path, [item for part in pool.map(_forecast_symbol, jobs) for item in part])
        forecasts[model] = read_forecasts(path)
    report = {
        "disclaimer": "Historical simulation only. No broker connection or orders.",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": args.source,
        "history_start": HISTORY_START.isoformat(),
        "validation": [VALIDATION_START.isoformat(), VALIDATION_END.isoformat()],
        "horizon_sessions": HORIZON,
        "rebalance_every_sessions": EVERY,
        "fee_bps_each_side": str(FEE_BPS),
        "slippage_bps_each_side": str(SLIPPAGE_BPS),
        "data_sha256": manifest,
        **compare(bars, forecasts, workers=args.workers),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    text = render(report)
    (args.output / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
