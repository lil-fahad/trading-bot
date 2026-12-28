"""Command line for strategy validation and paper signals. No network and no orders."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from decimal import Decimal
from pathlib import Path

from sim_portfolio import SimConfig, SimPortfolioError, load_prices_csv

from .research import DEFAULT_RISK, default_forecasters, evaluate, render_markdown


def _load(paths: list[Path]):
    bars = []
    for path in paths:
        bars.extend(load_prices_csv(path))
    return bars


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strategy_lab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="Backtest the grid and test whether it beats luck")
    validate.add_argument("--prices", type=Path, nargs="+", required=True, help="CSV files with date,close,symbol")
    validate.add_argument("--output", type=Path, required=True)
    validate.add_argument("--fee-bps", default="1")
    validate.add_argument("--slippage-bps", default="5")
    validate.add_argument("--fraction", default=None, help="Equity per position; default is 1 / number of symbols")
    validate.add_argument("--train-years", type=int, default=5)
    validate.add_argument("--no-risk", action="store_true", help="Skip the variants that use risk limits")
    validate.add_argument(
        "--extra-trials", type=int, default=0,
        help="Other configurations you already tried on this data; raises the hurdle",
    )
    signals = sub.add_parser("signals", help="Write the latest session's signals for sim_portfolio record")
    signals.add_argument("--prices", type=Path, nargs="+", required=True)
    signals.add_argument("--strategy", choices=[rule.source for rule in default_forecasters()], required=True)
    signals.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        bars = _load(args.prices)
        if args.command == "signals":
            return _write_signals(args, bars)
        fraction = args.fraction or str(Decimal("1") / len({bar.symbol for bar in bars}))
        config = SimConfig(
            fee_bps=Decimal(args.fee_bps),
            slippage_bps=Decimal(args.slippage_bps),
            fraction=Decimal(fraction).quantize(Decimal("0.0001"), rounding="ROUND_DOWN"),
        )
        report = evaluate(
            bars,
            config=config,
            risk=None if args.no_risk else DEFAULT_RISK,
            train_sessions=args.train_years * 252,
            extra_trials=args.extra_trials,
            progress=lambda name: print(f"done {name}", file=sys.stderr, flush=True),
        )
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        text = render_markdown(report)
        (args.output / "validation.md").write_text(text, encoding="utf-8")
        print(text)
        return 0
    except (SimPortfolioError, ArithmeticError, ValueError, OSError) as exc:
        print(str(exc) or exc.__class__.__name__, file=sys.stderr)
        return 2


def _write_signals(args, bars) -> int:
    rule = next(rule for rule in default_forecasters() if rule.source == args.strategy)
    grouped: dict[str, list] = {}
    for bar in sorted(bars, key=lambda bar: bar.date):
        grouped.setdefault(bar.symbol, []).append(bar)
    latest = max(bar.date for bar in bars)
    stale = sorted(symbol for symbol, series in grouped.items() if series[-1].date != latest)
    if stale:
        raise SimPortfolioError(f"No price on {latest.isoformat()} for: {', '.join(stale)}.")
    rows = [signal for symbol, series in sorted(grouped.items()) if (signal := rule.forecast(symbol, series))]
    if not rows:
        print(f"{latest.isoformat()} is not a rebalance session for {args.strategy}, or history is too short.")
        return 0
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["symbol", "as_of", "horizon", "direction", "source"])
        for row in rows:
            writer.writerow([row.symbol, row.as_of.isoformat(), row.horizon, row.direction, row.source])
    longs = [row.symbol for row in rows if row.direction == "long"]
    print(f"{latest.isoformat()}: {len(longs)} long, {len(rows) - len(longs)} flat. Paper signals only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
