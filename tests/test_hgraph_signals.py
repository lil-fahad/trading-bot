from __future__ import annotations

import pytest

pytest.importorskip("hgraph")
from hgraph.test import eval_node

from hgraph_signals.graphs import forecast_candidate


def test_forecast_candidate_emits_only_thresholded_high_confidence_signals():
    result = eval_node(
        forecast_candidate,
        [0.02, 0.005, -0.03, 0.04],
        [0.80, 0.95, 0.75, 0.40],
    )
    assert result == ["BUY", None, "SELL", None]


def test_forecast_candidate_requires_same_cycle_forecast_and_confidence_ticks():
    # A missing tick is not a value update in HGraph. The graph must not pair
    # a new confidence score with the previous cycle's forecast (or vice versa).
    result = eval_node(
        forecast_candidate,
        [0.03, None, -0.04, None, 0.05],
        [0.90, 0.95, None, 0.90, 0.80],
    )
    assert result == ["BUY", None, None, None, "BUY"]


def test_forecast_candidate_rejects_invalid_values():
    result = eval_node(
        forecast_candidate,
        [float("nan"), 0.03, -0.04, 0.04],
        [0.90, 1.20, 0.90, 0.0],
    )
    assert result == [None, None, "SELL", None]


def test_short_candidates_can_be_disabled():
    result = eval_node(
        forecast_candidate,
        [-0.05, 0.05],
        [0.90, 0.90],
        allow_short=False,
    )
    assert result == [None, "BUY"]


def test_invalid_wiring_time_thresholds_are_rejected():
    with pytest.raises(ValueError, match="min_abs_return"):
        eval_node(forecast_candidate, [0.02], [0.90], min_abs_return=0.0)
    with pytest.raises(ValueError, match="min_confidence"):
        eval_node(forecast_candidate, [0.02], [0.90], min_confidence=1.1)
