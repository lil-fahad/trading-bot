"""Run a real-market, costed, walk-forward paper backtest.

Fetches public daily bars from Stooq, uses cached Chronos weights, and writes
summary/equity/trade artifacts. This script has no broker integration.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
import sys

# Ensure repository-root packages are importable when this file is run by path.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from pretrained_forecast.us_data import fetch_us_daily, write_bars_csv
from sim_portfolio import PretrainedForecastForecaster, SimConfig, SimulatedPortfolio, load_prices_csv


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


def run_symbol(args, symbol: str, start_date: date, output: Path, ledger: Path) -> dict:
    rows = fetch_us_daily(symbol, args.source)
    rows = [row for row in rows if date.fromisoformat(row["date"]) >= start_date]
    rows.sort(key=lambda row: row["date"])
    if len(rows) < 40:
        raise RuntimeError(f"{symbol}: only {len(rows)} valid daily bars after {start_date}; refusing a weak sample.")

    raw_csv = output / "prices" / f"{symbol}.csv"
    write_bars_csv(raw_csv, rows)
    bars = load_prices_csv(raw_csv, symbol=symbol)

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
        "data_start": bars[0].date.isoformat(),
        "data_end": bars[-1].date.isoformat(),
        "price_rows": len(bars),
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
    parser.add_argument("--source", choices=["stooq", "yfinance"], default="stooq")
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
    if args.horizon < 1 or args.horizon > 64:
        parser.error("--horizon must be between 1 and 64")
    if args.rebalance_every < 1:
        parser.error("--rebalance-every must be positive")

    start_date = args.start_date or (date.today() - timedelta(days=365 * args.years))
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    ledger = args.output / "paper-ledger.sqlite3"
    for symbol in args.symbols:
        ticker = symbol.strip().upper()
        print(f"Fetching and replaying {ticker} from {start_date}...", flush=True)
        summary = run_symbol(args, ticker, start_date, args.output, ledger)
        summaries.append(summary)
        print(json.dumps(summary, indent=2), flush=True)

    report = {
        "disclaimer": "Historical simulation only. No broker connection or orders. Past performance does not establish future results.",
        "start_date_requested": start_date.isoformat(),
        "model": args.model,
        "symbols": summaries,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    fields = [
        "symbol", "data_start", "data_end", "price_rows", "total_return",
        "benchmark_return", "excess_return", "max_drawdown", "sharpe",
        "win_rate", "profit_factor", "expectancy_usd", "closed_trades",
        "open_trades", "rejected_trades",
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
