"""Run a real-market, costed, walk-forward paper backtest.

Fetches raw Yahoo Finance closes plus corporate actions, uses cached Chronos weights,
and writes summary/equity/trade artifacts. This script has no broker integration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from pretrained_forecast.us_data import fetch_us_daily, write_bars_csv
from sim_portfolio import PretrainedForecastForecaster, SimConfig, SimulatedPortfolio, load_prices_csv
from sim_portfolio.market import nyse_sessions
from pretrained_forecast.settings import MAX_HORIZON


def validate_horizon(horizon: int) -> int:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1 or horizon >= MAX_HORIZON:
        raise ValueError(
            f"horizon must be between 1 and {MAX_HORIZON - 1}; "
            "next-close execution needs one extra forecast step"
        )
    return horizon


def trade_statistics(path: Path) -> dict:
    pnls = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") == "closed" and row.get("pnl"):
                pnls.append(Decimal(row["pnl"]))
    gains = sum((pnl for pnl in pnls if pnl > 0), Decimal("0"))
    losses = -sum((pnl for pnl in pnls if pnl < 0), Decimal("0"))
    expectancy = None if not pnls else sum(pnls, Decimal("0")) / Decimal(len(pnls))
    profit_factor = None if losses == 0 else gains / losses
    return {
        "profit_factor": None if profit_factor is None else str(profit_factor.quantize(Decimal("0.0001"))),
        "expectancy_usd": None if expectancy is None else str(expectancy.quantize(Decimal("0.01"))),
        "gross_profit_usd": str(gains.quantize(Decimal("0.01"))),
        "gross_loss_usd": str(losses.quantize(Decimal("0.01"))),
    }


def validate_session_coverage(bars, symbol: str, start_date: date, end_date_exclusive: date) -> int:
    if not bars:
        raise RuntimeError(f"{symbol}: no validated price bars.")
    dates = [bar.date for bar in bars]
    if any(left >= right for left, right in zip(dates, dates[1:])):
        raise RuntimeError(f"{symbol}: price dates are not strictly increasing.")
    if end_date_exclusive <= start_date:
        raise RuntimeError("The requested backtest date range is empty.")
    expected = tuple(nyse_sessions(start_date, end_date_exclusive - timedelta(days=1)))
    actual = tuple(dates)
    if actual != expected:
        actual_set, expected_set = set(actual), set(expected)
        missing = sorted(expected_set - actual_set)
        unexpected = sorted(actual_set - expected_set)
        sample = ", ".join(day.isoformat() for day in missing[:5])
        raise RuntimeError(
            f"{symbol}: data does not cover the requested NYSE sessions "
            f"(missing={len(missing)}, unexpected={len(unexpected)}; examples={sample}); "
            "refusing to backtest a partial or gapped series."
        )
    return len(expected)


def run_symbol(args, symbol: str, start_date: date, end_date: date, output: Path, ledger: Path) -> dict:
    rows = fetch_us_daily(symbol, args.source, start=start_date, end=end_date)
    rows = [row for row in rows if start_date.isoformat() <= row["date"] < end_date.isoformat()]
    rows.sort(key=lambda row: row["date"])
    if len(rows) < 40:
        raise RuntimeError(f"{symbol}: only {len(rows)} valid daily bars after {start_date}; refusing a weak sample.")

    raw_csv = output / "prices" / f"{symbol}.csv"
    write_bars_csv(raw_csv, rows)
    bars = load_prices_csv(raw_csv, symbol=symbol)
    expected_sessions = validate_session_coverage(bars, symbol, start_date, end_date)
    data_sha256 = hashlib.sha256(raw_csv.read_bytes()).hexdigest()

    forecaster = PretrainedForecastForecaster(
        model=args.model,
        horizon=args.horizon,
        threshold=Decimal(args.threshold),
        min_confidence=Decimal(args.min_confidence),
        cache_dir=args.cache_dir,
        device="cpu",
        enabled=True,
        allow_download=False,
        rebalance_every=args.rebalance_every,
    )
    config = SimConfig(
        starting_cash=Decimal(args.starting_cash),
        fill_rule="next_close",
        fee_bps=Decimal(args.fee_bps),
        slippage_bps=Decimal(args.slippage_bps),
        fraction=Decimal(args.position_fraction),
        max_gross_fraction=Decimal("1"),
        allow_short=False,
    )
    summary = SimulatedPortfolio.replay(
        ledger,
        f"wf-{symbol.lower()}",
        bars,
        forecaster,
        config=config,
        name=f"{symbol} Chronos walk-forward paper",
        replace=True,
    )
    symbol_dir = output / symbol
    equity_csv, trades_csv = SimulatedPortfolio(ledger).export_csv(f"wf-{symbol.lower()}", symbol_dir)
    summary.update(trade_statistics(trades_csv))
    summary.update({
        "symbol": symbol,
        "source": args.source,
        "currency": "USD",
        "benchmark_policy": "buy_and_hold_matched_initial_allocation; same initial capital fraction as strategy; residual cash remains uninvested",
        "adjustment_policy": "yahoo_close_split_adjusted_dividends_separate",
        "corporate_actions": "dividends credited/debited; split ratios retained as provenance because Yahoo Close is already split-adjusted",
        "short_positions_enabled": False,
        "short_borrow_cost_policy": "short positions disabled until reliable borrow-fee data is available",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_start": start_date.isoformat(),
        "requested_end_exclusive": end_date.isoformat(),
        "data_start": bars[0].date.isoformat(),
        "data_end": bars[-1].date.isoformat(),
        "price_rows": len(bars),
        "expected_nyse_sessions": expected_sessions,
        "missing_nyse_sessions": 0,
        "data_sha256": data_sha256,
        "model": args.model,
        "horizon_sessions": args.horizon,
        "rebalance_every_sessions": args.rebalance_every,
        "threshold": args.threshold,
        "min_confidence": args.min_confidence,
        "fee_bps_each_side": args.fee_bps,
        "slippage_bps_each_side": args.slippage_bps,
        "fill_rule": "next_close",
        "equity_csv": str(equity_csv.relative_to(output)),
        "trades_csv": str(trades_csv.relative_to(output)),
    })
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Costed real-market walk-forward paper backtest; no live trading.")
    parser.add_argument("--symbols", nargs="+", default=["AAPL", "MSFT", "NVDA", "SPY"])
    parser.add_argument("--source", choices=["yfinance", "yahoo_browser"], default="yfinance")
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--start-date", type=date.fromisoformat)
    parser.add_argument("--model", choices=["chronos-bolt-tiny", "timesfm-2.5"], default="chronos-bolt-tiny")
    parser.add_argument("--cache-dir", type=Path, default=Path("models/pretrained"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/real-market-backtest"))
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--rebalance-every", type=int, default=5)
    parser.add_argument("--threshold", default="0.002")
    parser.add_argument("--min-confidence", default="0.35")
    parser.add_argument("--starting-cash", default="10000")
    parser.add_argument("--position-fraction", default="0.10")
    parser.add_argument("--fee-bps", default="1")
    parser.add_argument("--slippage-bps", default="5")
    args = parser.parse_args()

    if args.years < 1 or args.years > 10:
        parser.error("--years must be between 1 and 10")
    try:
        validate_horizon(args.horizon)
    except ValueError as exc:
        parser.error(str(exc))
    if args.rebalance_every < 1:
        parser.error("--rebalance-every must be positive")

    start_date = args.start_date or (date.today() - timedelta(days=365 * args.years))
    end_date = date.today()  # exclusive; avoids using an unfinished current NYSE session
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    ledger = args.output / "paper-ledger.sqlite3"
    for symbol in args.symbols:
        ticker = symbol.strip().upper()
        print(f"Fetching and replaying {ticker} from {start_date}...", flush=True)
        summary = run_symbol(args, ticker, start_date, end_date, args.output, ledger)
        summaries.append(summary)
        print(json.dumps(summary, indent=2), flush=True)

    report = {
        "disclaimer": "Historical simulation only. No broker connection or orders. Past performance does not establish future results.",
        "data_source_policy": "One explicitly selected provider per run; no silent provider fallback.",
        "start_date_requested": start_date.isoformat(),
        "end_date_exclusive": end_date.isoformat(),
        "model": args.model,
        "symbols": summaries,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    fields = [
        "symbol", "source", "data_start", "data_end", "price_rows",
        "expected_nyse_sessions", "missing_nyse_sessions", "data_sha256",
        "total_return", "benchmark_return", "excess_return", "max_drawdown",
        "sharpe", "win_rate", "profit_factor", "expectancy_usd", "closed_trades",
        "open_trades", "rejected_trades", "short_positions_enabled",
        "benchmark_policy", "adjustment_policy", "corporate_actions",
    ]
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow({field: row.get(field) for field in fields})
    print(f"Backtest artifacts written to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
