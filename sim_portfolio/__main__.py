"""Command line for the local simulated portfolio. No network and no orders."""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal
from pathlib import Path

from .constants import DISCLAIMER, MODULE_TITLE
from .market import TIMEZONE
from .engine import SimConfig
from .errors import SimPortfolioError
from .ledger import SimulatedPortfolio
from .prices import load_prices_csv, load_signals_csv
from .risk import RiskPolicy
from .telegram_cmd import read_only_summary_command


def _config_from_args(args) -> SimConfig:
    fixed = None if args.fixed_notional is None else Decimal(args.fixed_notional)
    sizing = "fixed_notional" if fixed is not None else "fraction_of_equity"
    return SimConfig(
        starting_cash=Decimal(args.cash),
        fill_rule=args.fill_rule,
        fee_bps=Decimal(args.fee_bps),
        slippage_bps=Decimal(args.slippage_bps),
        sizing=sizing,
        fraction=Decimal(args.fraction),
        fixed_notional=fixed,
        max_gross_fraction=Decimal(args.max_gross),
        risk=_risk_from_args(args),
    )


def _risk_from_args(args) -> RiskPolicy | None:
    limits = {
        "stop_loss": args.stop_loss,
        "trailing_stop": args.trailing_stop,
        "target_volatility": args.target_volatility,
        "max_open_positions": args.max_positions,
        "daily_loss_limit": args.daily_loss_limit,
        "max_drawdown": args.max_drawdown,
        "drawdown_cooldown_sessions": args.drawdown_cooldown,
    }
    if all(value is None for value in limits.values()):
        return None
    return RiskPolicy(**limits)


def _add_cost_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cash", default="100000.00", help="Starting virtual cash in USD")
    parser.add_argument("--fill-rule", choices=("next_close", "signal_close"), default="next_close")
    parser.add_argument("--fee-bps", default="1")
    parser.add_argument("--slippage-bps", default="5")
    parser.add_argument("--fraction", default="0.10")
    parser.add_argument("--fixed-notional", default=None)
    parser.add_argument("--max-gross", default="1")
    risk = parser.add_argument_group("risk limits (all off by default; stops fill at the next close)")
    risk.add_argument("--stop-loss", default=None, help="Loss from entry that closes a position, e.g. 0.08")
    risk.add_argument("--trailing-stop", default=None, help="Decline from the best close that closes a position")
    risk.add_argument("--target-volatility", default=None, help="Annualized volatility per position; only shrinks size")
    risk.add_argument("--max-positions", type=int, default=None)
    risk.add_argument("--daily-loss-limit", default=None, help="Session loss that blocks entries next session")
    risk.add_argument("--max-drawdown", default=None, help="Drawdown that liquidates and halts entries")
    risk.add_argument("--drawdown-cooldown", type=int, default=None, help="Sessions to stay halted; default is permanent")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sim_portfolio",
        description=(
            f"{MODULE_TITLE}. US equities in USD on the NYSE calendar ({TIMEZONE}). "
            f"Example symbols: AAPL, MSFT, NVDA. {DISCLAIMER}"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    replay = sub.add_parser("replay", help="Backtest signals against a local price CSV")
    replay.add_argument("--ledger", type=Path, required=True)
    replay.add_argument("--portfolio", required=True)
    replay.add_argument("--prices", type=Path, required=True)
    replay.add_argument("--signals", type=Path, required=True)
    replay.add_argument(
        "--symbol",
        default=None,
        help="US ticker when the price CSV has no symbol column, for example AAPL",
    )
    replay.add_argument("--replace", action="store_true")
    _add_cost_args(replay)

    init = sub.add_parser("init", help="Create an empty virtual portfolio")
    init.add_argument("--ledger", type=Path, required=True)
    init.add_argument("--portfolio", required=True)
    _add_cost_args(init)

    ingest = sub.add_parser("ingest", help="Store closes from a local CSV")
    ingest.add_argument("--ledger", type=Path, required=True)
    ingest.add_argument("--prices", type=Path, required=True)
    ingest.add_argument("--symbol", default=None, help="US ticker when the price CSV has no symbol column, for example AAPL")

    record = sub.add_parser("record", help="Record forecasts without requiring later prices yet")
    record.add_argument("--ledger", type=Path, required=True)
    record.add_argument("--portfolio", required=True)
    record.add_argument("--signals", type=Path, required=True)

    advance = sub.add_parser("advance", help="Score stored forecasts and simulate fills")
    advance.add_argument("--ledger", type=Path, required=True)
    advance.add_argument("--portfolio", required=True)

    report = sub.add_parser("report", help="Print the read-only summary JSON")
    report.add_argument("--ledger", type=Path, required=True)
    report.add_argument("--portfolio", required=True)

    export = sub.add_parser("export", help="Write equity.csv and trades.csv")
    export.add_argument("--ledger", type=Path, required=True)
    export.add_argument("--portfolio", required=True)
    export.add_argument("--out-dir", type=Path, required=True)

    telegram = sub.add_parser("telegram-summary", help="Owner-only summary. Off unless --enable is set")
    telegram.add_argument("--ledger", type=Path, required=True)
    telegram.add_argument("--text", required=True)
    telegram.add_argument("--sender-chat-id", type=int, required=True)
    telegram.add_argument("--owner-chat-id", type=int, required=True)
    telegram.add_argument("--enable", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "replay":
            prices = load_prices_csv(args.prices, args.symbol)
            signals = load_signals_csv(args.signals)
            summary = SimulatedPortfolio.replay(
                args.ledger,
                args.portfolio,
                prices,
                signals,
                _config_from_args(args),
                replace=args.replace,
            )
            json.dump(summary, sys.stdout, indent=2, ensure_ascii=False)
            sys.stdout.write("\n")
            return 0
        if args.command == "init":
            SimulatedPortfolio(args.ledger).create_portfolio(args.portfolio, _config_from_args(args))
            print(f"Created virtual portfolio {args.portfolio}. {DISCLAIMER}")
            return 0
        if args.command == "ingest":
            bars = load_prices_csv(args.prices, args.symbol)
            count = SimulatedPortfolio(args.ledger).ingest_prices(bars)
            print(f"Stored {count} new price rows.")
            return 0
        if args.command == "record":
            signals = load_signals_csv(args.signals)
            count = SimulatedPortfolio(args.ledger).record_signals(args.portfolio, signals)
            print(f"Recorded {count} new forecasts.")
            return 0
        if args.command == "advance":
            summary = SimulatedPortfolio(args.ledger).advance(args.portfolio)
            json.dump(summary, sys.stdout, indent=2, ensure_ascii=False)
            sys.stdout.write("\n")
            return 0
        if args.command == "report":
            summary = SimulatedPortfolio(args.ledger).summary(args.portfolio)
            json.dump(summary, sys.stdout, indent=2, ensure_ascii=False)
            sys.stdout.write("\n")
            return 0
        if args.command == "export":
            equity, trades = SimulatedPortfolio(args.ledger).export_csv(args.portfolio, args.out_dir)
            print(equity)
            print(trades)
            return 0
        if args.command == "telegram-summary":
            if not args.enable:
                print("Simulated portfolio Telegram summary is off.")
                return 0
            text = read_only_summary_command(
                args.text,
                args.sender_chat_id,
                SimulatedPortfolio(args.ledger),
                enabled=True,
                owner_chat_id=args.owner_chat_id,
            )
            if text:
                print(text)
            return 0
    except (SimPortfolioError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print("Unknown command.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
