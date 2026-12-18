from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

pytest.importorskip("hgraph")

from hgraph_signals.forecaster import HGraphGatedForecaster
from sim_portfolio.prices import PriceBar
from sim_portfolio.signals import ForecastSignal


class FixedForecaster:
    def __init__(self, signal):
        self.signal = signal

    def forecast(self, symbol, history):
        return self.signal


def sample_signal(direction="long", confidence="0.90", target_return="0.03"):
    return ForecastSignal(
        symbol="SPY",
        as_of=date(2024, 1, 2),
        horizon=5,
        direction=direction,
        source="test",
        confidence=None if confidence is None else Decimal(confidence),
        target_return=None if target_return is None else Decimal(target_return),
    )


def test_hgraph_gate_preserves_qualified_long_signal():
    signal = sample_signal()
    gated = HGraphGatedForecaster(FixedForecaster(signal))
    assert gated.forecast("SPY", []) is signal


def test_hgraph_gate_rejects_low_confidence_and_small_moves():
    low_confidence = HGraphGatedForecaster(
        FixedForecaster(sample_signal(confidence="0.50"))
    )
    small_move = HGraphGatedForecaster(
        FixedForecaster(sample_signal(target_return="0.005"))
    )
    assert low_confidence.forecast("SPY", []) is None
    assert small_move.forecast("SPY", []) is None


def test_hgraph_gate_disables_shorts_by_default():
    gated = HGraphGatedForecaster(
        FixedForecaster(sample_signal(direction="short", target_return="-0.04"))
    )
    assert gated.forecast("SPY", []) is None


def test_hgraph_gate_can_allow_a_qualified_short():
    signal = sample_signal(direction="short", target_return="-0.04")
    gated = HGraphGatedForecaster(
        FixedForecaster(signal), allow_short=True
    )
    assert gated.forecast("SPY", []) is signal


def test_hgraph_gate_rejects_direction_return_disagreement():
    gated = HGraphGatedForecaster(
        FixedForecaster(sample_signal(direction="long", target_return="-0.04")),
        allow_short=True,
    )
    assert gated.forecast("SPY", []) is None


def test_hgraph_gate_fails_closed_without_confidence_or_target():
    missing_confidence = HGraphGatedForecaster(
        FixedForecaster(sample_signal(confidence=None))
    )
    missing_target = HGraphGatedForecaster(
        FixedForecaster(sample_signal(target_return=None))
    )
    assert missing_confidence.forecast("SPY", []) is None
    assert missing_target.forecast("SPY", []) is None


def test_hgraph_gate_rejects_invalid_thresholds_before_replay():
    with pytest.raises(ValueError, match="min_abs_return"):
        HGraphGatedForecaster(FixedForecaster(sample_signal()), min_abs_return=0)
    with pytest.raises(ValueError, match="min_confidence"):
        HGraphGatedForecaster(FixedForecaster(sample_signal()), min_confidence=1.1)
