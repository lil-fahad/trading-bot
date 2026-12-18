"""Command-line entry point for the optional NVIDIA portfolio optimizer."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sim_portfolio.prices import load_prices_csv

from .optimizer import NvidiaPortfolioConfig, NvidiaPortfolioUnavailable, PortfolioDataError, optimize_mean_cvar


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nvidia_portfolio",
        description="Offline local-CSV Mean-CVaR portfolio optimization with NVIDIA cuOpt.",
    )
    parser.add_argument("--prices", type=Path, required=True, help="Local date,close,symbol CSV; no network fetch.")
    parser.add_argument("--tickers", nargs="*", default=None, help="Optional ticker allow-list.")
    parser.add_argument("--risk-aversion", type=float, default=1.0)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--max-weight", type=float, default=1.0)
    parser.add_argument("--scenarios", type=int, default=10_000)
    parser.add_argument("--min-sessions", type=int, default=60)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        bars = load_prices_csv(args.prices)
        config = NvidiaPortfolioConfig(
            risk_aversion=args.risk_aversion,
            confidence=args.confidence,
            max_weight=args.max_weight,
            scenarios=args.scenarios,
            min_sessions=args.min_sessions,
        )
        report = optimize_mean_cvar(bars, tickers=args.tickers, config=config)
        print(json.dumps(report.as_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except (NvidiaPortfolioUnavailable, PortfolioDataError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
