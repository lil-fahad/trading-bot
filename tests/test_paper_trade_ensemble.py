from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from scripts.paper_trade_ensemble import CONTEXT, last_closed_session, run, trial_config
from sim_portfolio import SimPortfolioError
from sim_portfolio.market import nyse_sessions

DAYS = nyse_sessions(date(2024, 1, 2), date(2026, 3, 31))
FIRST = CONTEXT + 20


def history(until, scale=1.0):
    return {
        symbol: [{"date": day.isoformat(), "symbol": symbol, "close": f"{(100 + index * 0.1) * scale:.4f}",
                  "volume": "1000", "dividend": "0", "split_ratio": "1"} for index, day in enumerate(DAYS[: until + 1])]
        for symbol in ("AAPL", "SPY")
    }


def up(closes, volumes, market):
    assert len(closes) == len(volumes) == len(market) == CONTEXT
    return {"direction": "up", "confidence": 0.2, "expected_return": 0.01}


def step(ledger, index, **kwargs):
    return run(ledger, history(index, **kwargs), up, DAYS[index])


def test_daily_runs_enter_at_the_next_close_and_exit_after_the_holding_period(tmp_path):
    ledger = tmp_path / "book.sqlite3"
    first = step(ledger, FIRST)
    assert first["new_forecasts"] == 2 and first["open_trades"] == 0
    assert step(ledger, FIRST + 1)["open_trades"] == 2
    for index in range(FIRST + 2, FIRST + 7):
        report = step(ledger, index)
    assert report["closed_trades"] == 2 and report["open_trades"] == 10


def test_rerunning_the_same_session_changes_nothing(tmp_path):
    ledger = tmp_path / "book.sqlite3"
    step(ledger, FIRST)
    before = step(ledger, FIRST + 1)
    after = step(ledger, FIRST + 1)
    assert after["new_forecasts"] == 0
    assert after["equity"] == before["equity"] and after["open_trades"] == before["open_trades"]


def test_a_missed_session_gets_prices_but_no_late_forecast(tmp_path):
    ledger = tmp_path / "book.sqlite3"
    step(ledger, FIRST)
    report = step(ledger, FIRST + 3)
    assert report["new_forecasts"] == 2
    assert report["open_trades"] == 2  # only the first day's forecasts have an entry price


def test_a_split_restatement_stops_the_trial(tmp_path):
    ledger = tmp_path / "book.sqlite3"
    step(ledger, FIRST)
    with pytest.raises(SimPortfolioError, match="restated"):
        step(ledger, FIRST + 1, scale=0.5)


def test_five_daily_books_of_every_symbol_fit_the_account():
    assert trial_config(24).fraction * 24 * 5 <= Decimal(1)


def test_session_is_used_only_after_its_close():
    assert last_closed_session(datetime(2026, 3, 31, 19, 0, tzinfo=timezone.utc)) == date(2026, 3, 30)
    assert last_closed_session(datetime(2026, 3, 31, 21, 30, tzinfo=timezone.utc)) == date(2026, 3, 31)
