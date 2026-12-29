"""Typed HGraph graph for converting forecasts into paper-only candidates."""
from __future__ import annotations

from math import isfinite

from hgraph import TS, compute_node, graph


@compute_node(valid=())
def _classify_forecast(
    expected_return: TS[float],
    confidence: TS[float],
    min_abs_return: float,
    min_confidence: float,
    allow_short: bool,
) -> TS[str]:
    """Emit BUY/SELL candidates only when return and confidence gates pass."""
    # Forecast and confidence must tick in the same engine cycle. HGraph
    # retains prior values between ticks, so checking only .value would pair
    # stale forecasts with fresh confidence (or vice versa).
    if not expected_return.modified or not confidence.modified:
        return None
    if not expected_return.valid or not confidence.valid:
        return None
    move = expected_return.value
    score = confidence.value
    if not isfinite(move) or not isfinite(score) or not 0.0 <= score <= 1.0:
        return None
    if score < min_confidence:
        return None
    if move >= min_abs_return:
        return "BUY"
    if allow_short and move <= -min_abs_return:
        return "SELL"
    return None


@graph
def forecast_candidate(
    expected_return: TS[float],
    confidence: TS[float],
    min_abs_return: float = 0.01,
    min_confidence: float = 0.70,
    allow_short: bool = True,
) -> TS[str]:
    """Build a causal, paper-only candidate stream from forecast outputs.

    Thresholds are fixed at graph-wiring time. A missing/invalid input, low
    confidence, or sub-threshold return emits no candidate. This graph never
    submits, stages, or confirms an order.
    """
    if not isfinite(min_abs_return) or min_abs_return <= 0.0:
        raise ValueError("min_abs_return must be a finite positive number")
    if not isfinite(min_confidence) or not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be between 0 and 1")
    return _classify_forecast(
        expected_return,
        confidence,
        min_abs_return,
        min_confidence,
        allow_short,
    )
