from datetime import date
import sys
from types import SimpleNamespace

import pytest

from pretrained_forecast.errors import ForecastDependencyError, ForecastError
from pretrained_forecast.us_data import fetch_us_daily, fetch_yfinance, parse_daily_bars


class FakeFrame:
    empty = False

    def iterrows(self):
        return [
            (date(2026, 12, 15), {"Close": 101.25, "Volume": 1000}),
            (date(2026, 12, 16), {"Close": 102.50, "Volume": 1200}),
        ]


def test_yfinance_adapter_uses_requested_range_and_split_adjusted_closes(monkeypatch):
    calls = []

    class FakeTicker:
        def __init__(self, symbol):
            calls.append(("ticker", symbol))

        def history(self, **kwargs):
            calls.append(("history", kwargs))
            return FakeFrame()

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=FakeTicker))
    rows = fetch_yfinance("AAPL", start=date(2026, 12, 1), end=date(2026, 12, 18))

    assert calls[0] == ("ticker", "AAPL")
    assert calls[1][1] == {
        "interval": "1d",
        "auto_adjust": False,
        "actions": True,
        "start": "2026-12-01",
        "end": "2026-12-18",
    }
    assert [row["close"] for row in rows] == ["101.25", "102.5"]
    assert all(row["symbol"] == "AAPL" for row in rows)


def test_parser_rejects_dividend_adjusted_adj_close_only():
    with pytest.raises(ForecastError, match="Date and Close"):
        parse_daily_bars("Date,Adj Close,Volume\\n2026-12-15,100,1000\\n", "AAPL")


def test_yfinance_is_an_optional_import(monkeypatch):
    monkeypatch.delitem(sys.modules, "yfinance", raising=False)
    real_import = __import__

    def guarded(name, *args, **kwargs):
        if name == "yfinance":
            raise ImportError("blocked optional dependency")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", guarded)
    with pytest.raises(ForecastDependencyError, match="requirements-market-data"):
        fetch_yfinance("AAPL")


def test_provider_selection_never_silently_falls_back(monkeypatch):
    called = []
    monkeypatch.setattr("pretrained_forecast.us_data.fetch_yfinance", lambda *a, **k: called.append("yfinance") or [])
    monkeypatch.setattr("pretrained_forecast.us_data.fetch_stooq", lambda *a, **k: called.append("stooq") or [])
    fetch_us_daily("AAPL", source="yfinance")
    assert called == ["yfinance"]


class CorporateActionFrame:
    empty = False

    def iterrows(self):
        return [
            (date(2026, 12, 15), {"Close": 49.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0}),
            (date(2026, 12, 16), {"Close": 49.0, "Volume": 1200, "Dividends": 1.0, "Stock Splits": 2.0}),
        ]


def test_yfinance_rejects_close_series_that_repeats_split_adjustment(monkeypatch):
    class UnadjustedSplitFrame:
        empty = False

        def iterrows(self):
            return [
                (date(2026, 12, 15), {"Close": 100.0, "Volume": 1000, "Dividends": 0.0, "Stock Splits": 0.0}),
                (date(2026, 12, 16), {"Close": 50.0, "Volume": 1200, "Dividends": 0.0, "Stock Splits": 2.0}),
            ]

    class FakeTicker:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, **kwargs):
            return UnadjustedSplitFrame()

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=FakeTicker))
    with pytest.raises(ForecastError, match="not to be split-adjusted"):
        fetch_yfinance("AAPL", start=date(2026, 12, 1), end=date(2026, 12, 18))


def test_yfinance_preserves_split_adjusted_close_and_corporate_actions(monkeypatch):
    calls = []

    class FakeTicker:
        def __init__(self, symbol):
            calls.append(("ticker", symbol))

        def history(self, **kwargs):
            calls.append(("history", kwargs))
            return CorporateActionFrame()

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=FakeTicker))
    rows = fetch_yfinance("AAPL", start=date(2026, 12, 1), end=date(2026, 12, 18))

    assert calls[1][1]["auto_adjust"] is False
    assert calls[1][1]["actions"] is True
    assert rows[0]["close"] == "49"
    assert rows[1]["close"] == "49"
    assert rows[1]["dividend"] == "1"
    assert rows[1]["split_ratio"] == "2"



def test_provider_selection_routes_to_explicit_yahoo_browser_without_fallback(monkeypatch):
    called = []
    monkeypatch.setattr(
        "pretrained_forecast.yahoo_browser.fetch_yahoo_browser",
        lambda symbol, start=None, end=None: called.append((symbol, start, end)) or [{"date": "2026-12-15"}],
    )
    rows = fetch_us_daily("SPY", source="yahoo_browser", start=date(2026, 12, 15), end=date(2026, 12, 17))
    assert rows == [{"date": "2026-12-15"}]
    assert called == [("SPY", date(2026, 12, 15), date(2026, 12, 17))]
