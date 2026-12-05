"""Tests for deterministic signal cadence in walk-forward model replay."""

from datetime import date
from decimal import Decimal
from types import SimpleNamespace

from sim_portfolio.market import nyse_sessions
from sim_portfolio.prices import PriceBar
from sim_portfolio.pretrained import PretrainedForecastForecaster


def test_forecaster_emits_only_on_configured_rebalance_sessions():
    sessions = nyse_sessions(date(2024, 1, 2), date(2024, 2, 15))[:18]
    bars = [PriceBar(day, Decimal("100") + i, "AAPL") for i, day in enumerate(sessions)]
    calls = []

    def predict(prices, horizon, **kwargs):
        calls.append(len(prices))
        return SimpleNamespace(
            signal="up",
            confidence=0.9,
            expected_return=0.03,
            model_id="amazon/chronos-bolt-tiny",
            horizon=horizon,
        )

    forecaster = PretrainedForecastForecaster(
        horizon=5,
        enabled=True,
        rebalance_every=5,
        forecast_fn=predict,
    )
    emitted = [
        forecaster.forecast("AAPL", bars[:index])
        for index in range(1, len(bars) + 1)
    ]
    signals = [signal for signal in emitted if signal is not None]

    assert calls == [10, 15]
    assert [signal.as_of for signal in signals] == [sessions[9], sessions[14]]


def test_rebalance_every_must_be_a_positive_integer():
    import pytest

    from sim_portfolio.errors import SimPortfolioError

    with pytest.raises(SimPortfolioError):
        PretrainedForecastForecaster(rebalance_every=0)
