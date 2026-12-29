from datetime import date, datetime, timezone
from types import ModuleType, SimpleNamespace
import sys

import pytest

from pretrained_forecast.errors import ForecastError
from pretrained_forecast.yahoo_browser import fetch_yahoo_browser, parse_yahoo_chart_payload


def _epoch(day: int) -> int:
    return int(datetime(2026, 12, day, 14, 30, tzinfo=timezone.utc).timestamp())


def _payload():
    return {
        "chart": {
            "error": None,
            "result": [{
                "meta": {"symbol": "SPY", "currency": "USD"},
                "timestamp": [_epoch(15), _epoch(16)],
                "indicators": {"quote": [{
                    "close": [680.25, 681.5],
                    "volume": [1000000, 1200000],
                }]},
                "events": {
                    "dividends": {str(_epoch(16)): {"amount": 1.25}},
                    "splits": {str(_epoch(16)): {"numerator": 2, "denominator": 1}},
                },
            }],
        },
    }


def test_parse_yahoo_chart_payload_preserves_daily_prices_volume_and_actions():
    rows = parse_yahoo_chart_payload(
        _payload(), "SPY", start=date(2026, 12, 15), end=date(2026, 12, 17)
    )

    assert [row["date"] for row in rows] == ["2026-12-15", "2026-12-16"]
    assert [row["close"] for row in rows] == ["680.25", "681.5"]
    assert [row["volume"] for row in rows] == ["1000000", "1200000"]
    assert rows[1]["dividend"] == "1.25"
    assert rows[1]["split_ratio"] == "2"


def test_parse_yahoo_chart_payload_rejects_wrong_symbol():
    payload = _payload()
    with pytest.raises(ForecastError, match="symbol"):
        parse_yahoo_chart_payload(payload, "AAPL")


def test_parse_yahoo_chart_payload_rejects_non_usd_currency():
    payload = _payload()
    payload["chart"]["result"][0]["meta"]["currency"] = "CAD"
    with pytest.raises(ForecastError, match="USD"):
        parse_yahoo_chart_payload(payload, "SPY")


def test_parse_yahoo_chart_payload_rejects_provider_errors_and_empty_rows():
    payload = _payload()
    payload["chart"]["error"] = {"description": "rate limited"}
    with pytest.raises(ForecastError, match="Yahoo Finance"):
        parse_yahoo_chart_payload(payload, "SPY")

    payload = _payload()
    payload["chart"]["result"][0]["indicators"]["quote"][0]["close"] = [None, None]
    with pytest.raises(ForecastError, match="no valid daily"):
        parse_yahoo_chart_payload(payload, "SPY")



def test_browser_collector_opens_yahoo_history_then_reads_chart_in_same_session(monkeypatch):
    calls = []
    browser_state = {"closed": False}

    class FakeResponse:
        ok = True
        status = 200

        def json(self):
            return _payload()

    class FakePage:
        url = "https://finance.yahoo.com/quote/SPY/history/"

        def set_default_navigation_timeout(self, timeout):
            calls.append(("timeout", timeout))

        def goto(self, url, **kwargs):
            calls.append(("goto", url, kwargs))
            return None if "finance.yahoo.com/quote/" in url else FakeResponse()

    class FakeContext:
        def new_page(self):
            return FakePage()

    class FakeBrowser:
        def new_context(self, **kwargs):
            calls.append(("context", kwargs))
            return FakeContext()

        def close(self):
            browser_state["closed"] = True

    class FakeChromium:
        def launch(self, **kwargs):
            calls.append(("launch", kwargs))
            return FakeBrowser()

    class FakePlaywrightContext:
        def __enter__(self):
            return SimpleNamespace(chromium=FakeChromium())

        def __exit__(self, exc_type, exc, traceback):
            return False

    playwright_module = ModuleType("playwright")
    sync_api_module = ModuleType("playwright.sync_api")
    sync_api_module.sync_playwright = FakePlaywrightContext
    playwright_module.sync_api = sync_api_module
    monkeypatch.setitem(sys.modules, "playwright", playwright_module)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api_module)

    rows = fetch_yahoo_browser(
        "SPY", start=date(2026, 12, 15), end=date(2026, 12, 17)
    )

    navigations = [call[1] for call in calls if call[0] == "goto"]
    assert navigations[0] == "https://finance.yahoo.com/quote/SPY/history/"
    assert navigations[1].startswith("https://query1.finance.yahoo.com/v8/finance/chart/SPY?")
    assert "interval=1d" in navigations[1]
    assert "events=div%2Csplits" in navigations[1]
    assert [row["close"] for row in rows] == ["680.25", "681.5"]
    assert browser_state["closed"] is True


@pytest.mark.parametrize("invalid_volume", [1.5, -1, True, "1.5"])
def test_parse_yahoo_chart_payload_rejects_non_integer_or_negative_volume(invalid_volume):
    payload = _payload()
    payload["chart"]["result"][0]["indicators"]["quote"][0]["volume"][0] = invalid_volume

    with pytest.raises(ForecastError, match="volume or corporate actions"):
        parse_yahoo_chart_payload(payload, "SPY")



def test_parse_yahoo_chart_payload_matches_corporate_actions_by_utc_session_date():
    payload = _payload()
    # Yahoo event keys can be midnight UTC while daily quote timestamps are
    # the NYSE session open (14:30 UTC); both represent the same session date.
    midnight_utc = int(datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc).timestamp())
    payload["chart"]["result"][0]["events"] = {
        "dividends": {str(midnight_utc): {"amount": 1.25}},
        "splits": {str(midnight_utc): {"numerator": 2, "denominator": 1}},
    }

    rows = parse_yahoo_chart_payload(payload, "SPY")

    assert rows[1]["dividend"] == "1.25"
    assert rows[1]["split_ratio"] == "2"
