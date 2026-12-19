from datetime import date, datetime, timezone

import pytest

from pretrained_forecast.errors import ForecastError
from pretrained_forecast.yahoo_browser import parse_yahoo_chart_payload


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
