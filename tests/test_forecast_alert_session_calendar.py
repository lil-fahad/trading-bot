from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from forecast_alerts.session import in_nyse_regular_session


NYSE = ZoneInfo("America/New_York")


def test_alert_session_uses_nyse_full_day_holidays():
    christmas = datetime(2026, 12, 25, 11, 0, tzinfo=NYSE)
    assert in_nyse_regular_session(christmas) is False


def test_alert_session_stops_at_early_close():
    before_close = datetime(2026, 11, 27, 12, 59, tzinfo=NYSE)
    at_close = datetime(2026, 11, 27, 13, 0, tzinfo=NYSE)

    assert in_nyse_regular_session(before_close) is True
    assert in_nyse_regular_session(at_close) is False


def test_alert_session_keeps_regular_session_hours():
    assert in_nyse_regular_session(datetime(2026, 11, 30, 15, 59, tzinfo=NYSE)) is True
    assert in_nyse_regular_session(datetime(2026, 11, 30, 16, 0, tzinfo=NYSE)) is False


def test_alert_session_requires_timezone_aware_input():
    with pytest.raises(ValueError, match="timezone-aware"):
        in_nyse_regular_session(datetime(2026, 11, 30, 12, 0))
