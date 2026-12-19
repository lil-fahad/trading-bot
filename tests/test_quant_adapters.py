from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from quant_stack import FeatureFlags, MarketBar, MarketHistory, QuantRunRequest
from quant_stack.adapters.market_data import YahooFinanceDailyAdapter
from quant_stack.adapters.pretrained import PretrainedForecastAdapter
from quant_stack.errors import DataQualityError


def test_yahoo_adapter_builds_provenance_and_checks_full_nyse_range(monkeypatch):
    from sim_portfolio.market import nyse_sessions

    start, end = date(2026, 12, 15), date(2026, 12, 17)
    sessions = nyse_sessions(start, end)
    rows = [
        {"date": day.isoformat(), "close": str(100 + index), "symbol": "AAPL"}
        for index, day in enumerate(sessions)
    ]
    monkeypatch.setattr("pretrained_forecast.us_data.fetch_us_daily", lambda *a, **k: rows)
    request = QuantRunRequest("AAPL", start, end)
    result = YahooFinanceDailyAdapter().load(request)
    assert len(result.bars) == len(sessions)
    assert result.provenance.provider == "yfinance"
    assert result.provenance.adjusted is True
    assert len(result.provenance.sha256) == 64


def test_yahoo_adapter_rejects_missing_nyse_session(monkeypatch):
    from sim_portfolio.market import nyse_sessions

    start, end = date(2026, 12, 15), date(2026, 12, 17)
    sessions = nyse_sessions(start, end)
    rows = [
        {"date": day.isoformat(), "close": str(100 + index), "symbol": "AAPL"}
        for index, day in enumerate(sessions)
        if index != 1
    ]
    monkeypatch.setattr("pretrained_forecast.us_data.fetch_us_daily", lambda *a, **k: rows)
    with pytest.raises(DataQualityError, match="incomplete"):
        YahooFinanceDailyAdapter().load(QuantRunRequest("AAPL", start, end))


def test_pretrained_adapter_is_lazy_and_maps_existing_forecast_signal():
    calls = []

    class FakeEngine:
        def forecast(self, symbol, bars):
            calls.append((symbol, len(bars)))
            return SimpleNamespace(
                source="chronos-bolt-tiny",
                horizon=5,
                direction="long",
                target_return=Decimal("0.025"),
                confidence=Decimal("0.8"),
            )

    adapter = PretrainedForecastAdapter(
        enabled=True,
        engine_factory=lambda horizon, cadence: FakeEngine(),
    )
    history = MarketHistory(
        "AAPL",
        (MarketBar(date(2026, 12, 15), Decimal("100")), MarketBar(date(2026, 12, 16), Decimal("101"))),
        __import__("quant_stack").DataProvenance(
            "fixture",
            __import__("datetime").datetime.now(__import__("datetime").timezone.utc),
            date(2026, 12, 1),
            date(2026, 12, 18),
            "AAPL",
            "USD",
            True,
            2,
            "a" * 64,
        ),
    )
    result = adapter.predict(history, 5)
    assert result.direction == "long"
    assert result.model_id == "chronos-bolt-tiny"
    assert calls == [("AAPL", 2)]



def test_paper_adapter_binds_replay_to_requested_horizon(monkeypatch, tmp_path):
    from quant_stack.adapters.paper import SimPortfolioPaperAdapter
    from sim_portfolio import SimulatedPortfolio

    seen_horizons = []

    class HorizonAwareForecaster:
        horizon = 5
        rebalance_every = 3

        def forecast(self, symbol, price_bars):
            return None

        def forecast_with_horizon(self, symbol, price_bars, horizon):
            seen_horizons.append(horizon)
            return None

    def fake_replay(ledger_path, portfolio_id, bars, forecaster, **kwargs):
        forecaster.forecast("AAPL", bars)
        return {"total_return": "0.0"}

    monkeypatch.setattr(SimulatedPortfolio, "replay", staticmethod(fake_replay))
    history = MarketHistory(
        "AAPL",
        (MarketBar(date(2026, 12, 15), Decimal("100")),),
        __import__("quant_stack").DataProvenance(
            "fixture",
            __import__("datetime").datetime.now(__import__("datetime").timezone.utc),
            date(2026, 12, 15),
            date(2026, 12, 15),
            "AAPL",
            "USD",
            True,
            1,
            "e" * 64,
        ),
    )
    request = QuantRunRequest("AAPL", date(2026, 12, 15), date(2026, 12, 15), horizon=9)
    adapter = SimPortfolioPaperAdapter(ledger_dir=tmp_path)
    result = adapter.replay(history, request, HorizonAwareForecaster())

    assert result == {"total_return": "0.0"}
    assert seen_horizons == [9]


def test_pretrained_adapter_uses_explicit_replay_horizon_and_keeps_cadence():
    engine_calls = []

    class FakeEngine:
        def forecast(self, symbol, bars):
            return (symbol, len(bars))

    def factory(horizon, cadence):
        engine_calls.append((horizon, cadence))
        return FakeEngine()

    adapter = PretrainedForecastAdapter(
        horizon=5,
        rebalance_every=3,
        enabled=True,
        engine_factory=factory,
    )
    result = adapter.forecast_with_horizon("AAPL", [], 9)

    assert result == ("AAPL", 0)
    assert engine_calls == [(9, 3)]
