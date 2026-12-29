"""Forward paper trial of the PR 24 ensemble. Simulated fills only: no broker, no orders.

Run once after each NYSE close. Each run stores the new closes, records one
forecast per symbol for the session that just ended, and updates the ledger.
Missed sessions are never filled in later, so every forecast in the ledger was
made before its entry price existed.

One fifth of the book is rebalanced each session, because the backtest result
depended strongly on which day a weekly cycle started. The model bundle is
pinned by SHA-256 so it cannot change during the trial.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_DOWN
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from pretrained_forecast.us_data import fetch_us_daily
from sim_portfolio import ForecastSignal, PriceBar, SimConfig, SimPortfolioError, SimulatedPortfolio
from sim_portfolio.market import nyse_calendar

PORTFOLIO = "ensemble-trial"
HORIZON = 5
CONTEXT = 400  # sessions; matches scripts/export_research_forecasts.py
MAX_RESTATEMENT = Decimal("0.005")


def trial_config(symbol_count: int) -> SimConfig:
    fraction = (Decimal(1) / symbol_count / HORIZON).quantize(Decimal("0.000001"), rounding=ROUND_DOWN)
    return SimConfig(starting_cash=Decimal("100000"), fee_bps=Decimal("1"), slippage_bps=Decimal("5"), fraction=fraction)


def new_bars(rows: list[dict], symbol: str, stored: dict[date, Decimal], session: date) -> list[PriceBar]:
    """Bars after the last stored session. The first run stores only ``session``."""

    bars = {date.fromisoformat(row["date"]): row for row in rows}
    if session not in bars:
        raise SimPortfolioError(f"{symbol} has no close for {session.isoformat()} yet.")
    last = max(stored, default=None)
    if last is not None:
        if last not in bars:
            raise SimPortfolioError(f"{symbol} no longer has a close for {last.isoformat()}.")
        # Yahoo rewrites old closes after a split. Mixing both scales would invent a gain or loss.
        if abs(Decimal(bars[last]["close"]) / stored[last] - 1) > MAX_RESTATEMENT:
            raise SimPortfolioError(f"{symbol} closes were restated, probably by a split. Start a new trial ledger.")
    first = session if last is None else last + timedelta(days=1)
    return [
        PriceBar(day, Decimal(row["close"]), symbol, Decimal(row["dividend"]), Decimal(row["split_ratio"]))
        for day, row in sorted(bars.items()) if first <= day <= session
    ]


def make_signals(predict, history: dict[str, list[dict]], session: date) -> list[ForecastSignal]:
    market = {row["date"]: float(row["close"]) for row in history["SPY"]}
    signals = []
    for symbol, rows in sorted(history.items()):
        window = [row for row in rows if row["date"] <= session.isoformat()][-CONTEXT:]
        if len(window) < CONTEXT or window[-1]["date"] != session.isoformat():
            raise SimPortfolioError(f"{symbol} does not have {CONTEXT} sessions ending {session.isoformat()}.")
        result = predict(
            [float(row["close"]) for row in window],
            [float(row["volume"]) if row["volume"] else None for row in window],
            [market[row["date"]] for row in window],
        )
        signals.append(ForecastSignal(
            symbol=symbol, as_of=session, horizon=HORIZON, source="research_ensemble",
            direction="long" if result["direction"] == "up" else "flat",
            confidence=Decimal(repr(result["confidence"])), target_return=Decimal(repr(result["expected_return"])),
            signal_id=f"{symbol}-{session.isoformat()}",
        ))
    return signals


def run(ledger_path: Path, history: dict[str, list[dict]], predict, session: date) -> dict:
    book = SimulatedPortfolio(ledger_path)
    if PORTFOLIO not in book.portfolio_ids():
        book.create_portfolio(PORTFOLIO, trial_config(len(history)), "PR 24 ensemble paper trial")
    stored = book.stored_closes()
    if stored and set(stored) != set(history):
        raise SimPortfolioError("The trial's symbols cannot change after it starts.")
    if stored and all(max(closes) == session for closes in stored.values()):
        return {"session": session.isoformat(), "new_forecasts": 0, "long": [], **book.advance(PORTFOLIO)}
    signals = make_signals(predict, history, session)
    bars = [bar for symbol, rows in sorted(history.items()) for bar in new_bars(rows, symbol, stored.get(symbol, {}), session)]
    book.ingest_prices(bars)
    recorded = book.record_signals(PORTFOLIO, signals)
    summary = book.advance(PORTFOLIO)
    return {"session": session.isoformat(), "new_forecasts": recorded,
            "long": [item.symbol for item in signals if item.direction == "long"], **summary}


def last_closed_session(now: datetime) -> date:
    """Latest session that closed at least an hour ago, so the daily close is final."""

    schedule = nyse_calendar().schedule(start_date=(now - timedelta(days=10)).date(), end_date=now.date())
    closed = schedule[schedule["market_close"] + timedelta(hours=1) <= now]
    if closed.empty:
        raise SimPortfolioError("No recent NYSE session was found.")
    return closed.index[-1].date()


def main() -> int:
    parser = argparse.ArgumentParser(description="Forward paper trial with simulated fills; no live trading.")
    parser.add_argument("--research-src", type=Path, required=True, help="checkout of trading-bot PR 24")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--bundle-sha256", required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(args.bundle.read_bytes()).hexdigest() != args.bundle_sha256:
        parser.error("the bundle is not the one this trial started with")
    sys.path.append(str(args.research_src))
    import joblib
    from research_models.ensemble import predict_from_bundle
    from research_models.train import DEFAULT_SYMBOLS

    bundle = joblib.load(args.bundle)
    for pair in bundle["models"].values():
        for model in pair.values():
            if "n_jobs" in model.get_params():
                model.set_params(n_jobs=1)
    session = last_closed_session(datetime.now(timezone.utc))
    start = session - timedelta(days=CONTEXT * 2)
    history = {symbol: fetch_us_daily(symbol, "yfinance", start=start, end=session + timedelta(days=1)) for symbol in DEFAULT_SYMBOLS}
    report = run(args.ledger, history, lambda closes, volumes, market: predict_from_bundle(bundle, closes, volumes, market), session)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
