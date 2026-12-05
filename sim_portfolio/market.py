"""NYSE session calendar for the paper portfolio.

Sessions come from the local ``pandas_market_calendars`` NYSE calendar.
Open and close times are read in America/New_York. This module does not
download prices, call a broker, or place orders.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from functools import lru_cache

from .errors import SimPortfolioError

EXCHANGE = "NYSE"
TIMEZONE = "America/New_York"
CURRENCY = "USD"
TRADING_DAYS = 252
DEFAULT_SYMBOLS = ("AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "SPY")
SYMBOL_HINT = "AAPL, MSFT, or NVDA"
_SYMBOL = re.compile(r"[A-Z][A-Z0-9.-]{0,14}")


def normalize_symbol(symbol: object) -> str:
    """Uppercase a US ticker. Examples: AAPL, MSFT, NVDA, BRK.B."""

    cleaned = str(symbol).strip().upper()
    if not _SYMBOL.fullmatch(cleaned):
        raise SimPortfolioError(f"Invalid symbol. Example: {SYMBOL_HINT}.")
    return cleaned


@lru_cache(maxsize=1)
def nyse_calendar():
    """Return the NYSE calendar. Schedule data only; no market-data request."""

    import pandas_market_calendars as mcal

    calendar = mcal.get_calendar(EXCHANGE)
    zone = getattr(calendar, "tz", None)
    name = getattr(zone, "key", None) or str(zone)
    if name != TIMEZONE:
        raise SimPortfolioError(f"NYSE calendar timezone must be {TIMEZONE}.")
    return calendar


@lru_cache(maxsize=128)
def sessions_in_year(year: int) -> frozenset[date]:
    """NYSE session dates in ``year``, as America/New_York civil dates."""

    if isinstance(year, bool) or not isinstance(year, int):
        raise SimPortfolioError("year must be an integer.")
    start = date(year, 1, 1)
    end = date(year, 12, 31)
    schedule = nyse_calendar().schedule(start_date=start.isoformat(), end_date=end.isoformat())
    if len(schedule.index) == 0:
        return frozenset()
    opens = schedule["market_open"].dt.tz_convert(TIMEZONE)
    return frozenset(stamp.date() for stamp in opens)


def is_nyse_session(day: date) -> bool:
    """True when ``day`` is a regular or early-close NYSE session."""

    if isinstance(day, datetime) or not isinstance(day, date):
        return False
    return day in sessions_in_year(day.year)


def nyse_sessions(start: date, end: date) -> list[date]:
    """NYSE sessions from ``start`` through ``end``, inclusive, in order."""

    if (
        isinstance(start, datetime)
        or isinstance(end, datetime)
        or not isinstance(start, date)
        or not isinstance(end, date)
    ):
        raise SimPortfolioError("Session bounds must be calendar dates.")
    if end < start:
        raise SimPortfolioError("Session end is before the start.")
    days: list[date] = []
    for year in range(start.year, end.year + 1):
        for day in sorted(sessions_in_year(year)):
            if start <= day <= end:
                days.append(day)
    return days


def require_nyse_session(day: date, *, what: str = "Date") -> date:
    """Reject weekends, NYSE holidays, and timestamps."""

    if isinstance(day, datetime) or not isinstance(day, date):
        raise SimPortfolioError(f"{what} must be an NYSE session date in {TIMEZONE}.")
    if not is_nyse_session(day):
        raise SimPortfolioError(f"{what} {day.isoformat()} is not an NYSE session in {TIMEZONE}.")
    return day
