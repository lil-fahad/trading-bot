"""NYSE regular session, measured in America/New_York.

Weekends and the clock outside 09:30–16:00 Eastern are closed. This does not
consult a broker holiday calendar.
"""
from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

NYSE = ZoneInfo("America/New_York")
REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)


def in_nyse_regular_session(moment: datetime) -> bool:
    if moment.tzinfo is None or moment.tzinfo.utcoffset(moment) is None:
        raise ValueError("NYSE session checks need a timezone-aware timestamp.")
    local = moment.astimezone(NYSE)
    if local.weekday() >= 5:
        return False
    clock = local.timetz().replace(tzinfo=None)
    return REGULAR_OPEN <= clock < REGULAR_CLOSE
