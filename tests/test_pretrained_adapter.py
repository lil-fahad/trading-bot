"""Tests for the pretrained-model adapter to the paper portfolio."""

from datetime import date, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest

from sim_portfolio import SimConfig, SimulatedPortfolio
from sim_portfolio.errors import SimPortfolioError
from sim_portfolio.prices import PriceBar
from sim_portfolio.pretrained import PretrainedForecastForecaster


def history(count=8):
    # Consecutive NYSE sessions beginning 2024-01-02.
    from sim_portfolio.market import nyse_sessions

    days = nyse_sessions(date(2024, 1, 2), date(2024, 2, 1))[:count]
    return [PriceBar(day, Decimal("100") + index, "AAPL") for index, day in enumerate(days)]


def fake_result(*, signal="up", confidence=0.8, expected_return=0.025, model_id="chronos-bolt-tiny", horizon=5):
    return SimpleNamespace(
        signal=signal,
        confidence=confidence,
        expected_return=expected_return,
        model_id=model_id,
        horizon=horizon,
    )


def test_up_forecast_becomes_long_signal_with_model_metadata():
    forecaster = PretrainedForecastForecaster(
        horizon=5,
        threshold=Decimal("0.002"),
        min_confidence=Decimal("0.5"),
        forecast_fn=lambda prices, horizon, **kwargs: fake_result(horizon=horizon),
        enabled=True,
    )

    signal = forecaster.forecast("AAPL", history())

    assert signal is not None
    assert signal.symbol == "AAPL"
    assert signal.as_of == history()[-1].date
    assert signal.horizon == 5
    assert signal.direction == "long"
    assert signal.source == "chronos-bolt-tiny"
    assert signal.confidence == Decimal("0.8")
    assert signal.target_return == Decimal("0.025")


def test_down_forecast_becomes_short_signal():
    forecaster = PretrainedForecastForecaster(
        horizon=3,
        threshold=Decimal("0.002"),
        forecast_fn=lambda prices, horizon, **kwargs: fake_result(
            signal="down", expected_return=-0.03, horizon=horizon
        ),
        enabled=True,
    )

    signal = forecaster.forecast("AAPL", history())

    assert signal is not None
    assert signal.direction == "short"
    assert signal.target_return == Decimal("-0.03")


@pytest.mark.parametrize(
    ("model_signal", "confidence", "expected_return"),
    [
        ("up", 0.9, 0.001),
        ("up", 0.2, 0.03),
        ("down", 0.9, -0.001),
        ("flat", 0.9, 0.0),
    ],
)
def test_weak_or_flat_forecasts_are_recorded_as_flat(model_signal, confidence, expected_return):
    forecaster = PretrainedForecastForecaster(
        horizon=2,
        threshold=Decimal("0.002"),
        min_confidence=Decimal("0.5"),
        forecast_fn=lambda prices, horizon, **kwargs: fake_result(
            signal=model_signal,
            confidence=confidence,
            expected_return=expected_return,
            horizon=horizon,
        ),
        enabled=True,
    )

    signal = forecaster.forecast("AAPL", history())

    assert signal is not None
    assert signal.direction == "flat"


def test_insufficient_history_returns_no_signal_without_loading_model():
    calls = []
    forecaster = PretrainedForecastForecaster(
        horizon=5,
        forecast_fn=lambda *args, **kwargs: calls.append((args, kwargs)),
        enabled=True,
    )

    assert forecaster.forecast("AAPL", history(7)) is None
    assert calls == []


def test_invalid_model_output_is_rejected():
    forecaster = PretrainedForecastForecaster(
        horizon=5,
        forecast_fn=lambda prices, horizon, **kwargs: fake_result(confidence=1.5, horizon=horizon),
        enabled=True,
    )

    with pytest.raises(SimPortfolioError):
        forecaster.forecast("AAPL", history())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizon": 0},
        {"horizon": 64},
        {"horizon": 65},
        {"threshold": Decimal("-0.01")},
        {"min_confidence": Decimal("1.1")},
    ],
)
def test_invalid_adapter_configuration_is_rejected(kwargs):
    with pytest.raises(SimPortfolioError):
        PretrainedForecastForecaster(**kwargs)

def test_model_loading_is_disabled_by_default():
    calls = []
    forecaster = PretrainedForecastForecaster(
        forecast_fn=lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    assert forecaster.forecast("AAPL", history()) is None
    assert calls == []



def test_pretrained_adapter_replays_through_costed_paper_portfolio(tmp_path):
    from sim_portfolio.market import nyse_sessions

    days = nyse_sessions(date(2024, 1, 2), date(2024, 2, 15))[:12]
    bars = [
        PriceBar(day, Decimal("100") + index, "AAPL")
        for index, day in enumerate(days)
    ]
    forecaster = PretrainedForecastForecaster(
        horizon=2,
        threshold=Decimal("0.002"),
        min_confidence=Decimal("0.5"),
        forecast_fn=lambda prices, horizon, **kwargs: fake_result(
            signal="up",
            confidence=0.9,
            expected_return=0.03,
            model_id="amazon/chronos-bolt-tiny",
            horizon=horizon,
        ),
        enabled=True,
    )

    summary = SimulatedPortfolio.replay(
        tmp_path / "paper.sqlite3",
        "chronos-paper",
        bars,
        forecaster,
        config=SimConfig(
            starting_cash=Decimal("10000"),
            fee_bps=Decimal("10"),
            slippage_bps=Decimal("5"),
            fraction=Decimal("0.2"),
        ),
    )

    assert summary["closed_trades"] > 0
    assert summary["benchmark_return"] is not None
    assert summary["max_drawdown"] is not None
    assert summary["total_return"] is not None
