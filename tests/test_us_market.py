"""US-market session calendar, paper-only gate, and Sahm import aliases."""
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from telegram_bridge.ai_chat import _SYSTEM
from telegram_bridge.ai_tools import DEFAULT_SCAN_SYMBOLS
from telegram_bridge.config import Config, hash_password
from telegram_bridge.demo import demo_series
from telegram_bridge.market import Bar, MarketError, Series, completed_day, last_completed_nyse_session
from telegram_bridge.nyse import (
    is_early_close,
    is_market_open,
    is_nyse_session,
    is_regular_session,
    is_trading_session,
    next_session,
    next_trading_session,
)
from telegram_bridge.options_paper import _expiry, _next_weekday
from telegram_bridge.sahm_client import QuoteClient, SahmClient
from telegram_bridge.trading import LIVE_ORDERS_ENABLED, PAPER_BASE, AlpacaAPI, TradeError

NY = ZoneInfo("America/New_York")
TOKEN = "123456789:" + ("A" * 35)


def test_nyse_holidays_early_closes_and_hours():
    closed = [
        date(2024, 1, 1),
        date(2024, 1, 15),
        date(2024, 3, 29),
        date(2024, 5, 27),
        date(2024, 6, 19),
        date(2024, 7, 4),
        date(2024, 9, 2),
        date(2024, 11, 28),
        date(2024, 12, 25),
        date(2021, 12, 31),
        date(2022, 6, 20),
        date(2022, 12, 26),
        date(2023, 1, 2),
        date(2026, 7, 3),
        date(2026, 12, 5),
        date(2026, 12, 25),
    ]
    for day in closed:
        assert is_nyse_session(day) is False
        assert is_trading_session(day) is False
    assert is_nyse_session(date(2021, 6, 18)) is True
    assert is_nyse_session(date(2026, 12, 4)) is True
    assert is_early_close(date(2024, 7, 3)) is True
    assert is_early_close(date(2024, 11, 29)) is True
    assert is_early_close(date(2024, 12, 24)) is True
    assert is_early_close(date(2026, 7, 3)) is False
    assert next_session(date(2026, 7, 2)) == date(2026, 7, 6)
    assert next_trading_session(date(2026, 12, 25)) == date(2026, 12, 28)
    assert _next_weekday(date(2026, 12, 25)) == next_session(date(2026, 12, 25))
    assert is_regular_session(datetime(2026, 11, 27, 12, 0, tzinfo=NY)) is True
    assert is_market_open(datetime(2026, 11, 27, 13, 0, tzinfo=NY)) is False
    assert is_regular_session(datetime(2026, 12, 4, 15, 59, tzinfo=NY)) is True
    assert is_regular_session(datetime(2026, 12, 4, 16, 0, tzinfo=NY)) is False
    assert completed_day(datetime(2026, 12, 4, 17, 0, tzinfo=NY)) == date(2026, 12, 3)
    assert last_completed_nyse_session(datetime(2026, 12, 4, 18, 0, tzinfo=NY)) == date(2026, 12, 4)
    assert completed_day(datetime(2026, 11, 30, 10, 0, tzinfo=NY)) == date(2026, 11, 27)
    assert _expiry(0.9, datetime(2026, 12, 25, 10, 0, tzinfo=NY)) == "2026-12-28"
    assert _expiry(0.9, datetime(2026, 12, 4, 10, 0, tzinfo=NY)) == "2026-12-04"
    assert _expiry(0.9, datetime(2026, 11, 27, 13, 30, tzinfo=NY)) == "2026-11-30"


def test_demo_bars_and_holiday_rows_follow_the_nyse_calendar():
    series = demo_series(40)
    assert series.symbol == "DEMO"
    for bar in series.bars:
        assert is_nyse_session(date.fromisoformat(bar.date))
    with pytest.raises(MarketError, match="NYSE"):
        Series("AAPL", "local", "synthetic", (Bar("2024-12-25", 100.0, 100.0),),
               "2024-12-26T00:00:00+00:00").checked(date(2024, 12, 26))


def test_scan_defaults_and_prompt_are_us_equities():
    assert DEFAULT_SCAN_SYMBOLS == ("AAPL", "MSFT", "NVDA", "SPY")
    assert "AAPL" in _SYSTEM and "MSFT" in _SYSTEM and "NVDA" in _SYSTEM
    assert "USD" in _SYSTEM
    assert "America/New_York" in _SYSTEM
    assert "NYSE" in _SYSTEM
    assert "Arabic" in _SYSTEM
    assert "Live orders are disabled" in _SYSTEM


def test_live_orders_are_refused_and_sahm_imports_stay(tmp_path):
    assert LIVE_ORDERS_ENABLED is False
    assert QuoteClient is SahmClient
    with pytest.raises(ValueError, match="paper"):
        Config(
            bot_token=TOKEN,
            allowed_chat_ids=(111,),
            password_hash=hash_password("pw"),
            data_dir=tmp_path,
            trading_mode="live",
        )
    with pytest.raises(TradeError, match="Live orders"):
        AlpacaAPI("live", "key", "secret")
    paper = AlpacaAPI("paper", "key", "secret", client=object())
    assert paper.base == PAPER_BASE
    assert paper.mode == "paper"


def test_package_text_has_no_other_exchange_names():
    import telegram_bridge
    root = __import__("pathlib").Path(telegram_bridge.__file__).resolve().parent.parent
    blob = "\n".join(
        path.read_text(encoding="utf-8")
        for path in root.rglob("*")
        if path.is_file() and path.suffix in {".py", ".md", ".txt", ".toml"}
    )
    folded = blob.casefold()
    for word in ("tadawul", "tasi", "saudi", "riyadh", "asia/riyadh"):
        assert word not in folded
    assert "ريال" not in blob
