"""NYSE regular session windows from the official exchange schedule.

The schedule includes full-day holidays, daylight-saving changes, and early
closes. If the calendar dependency is unavailable, alert gating fails closed.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from sim_portfolio.market import nyse_calendar

NYSE = ZoneInfo("America/New_York")


def in_nyse_regular_session(moment: datetime) -> bool:
    if moment.tzinfo is None or moment.tzinfo.utcoffset(moment) is None:
        raise ValueError("NYSE session checks need a timezone-aware timestamp.")

    local = moment.astimezone(NYSE)
    day = local.date().isoformat()
    schedule = nyse_calendar().schedule(start_date=day, end_date=day)
    if schedule.empty:
        return False

    market_open = schedule.iloc[0]["market_open"].tz_convert(NYSE)
    market_close = schedule.iloc[0]["market_close"].tz_convert(NYSE)
    return market_open <= local < market_close
