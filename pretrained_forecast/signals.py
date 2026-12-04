"""Directional label from a median and a quantile band."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .errors import ForecastError
from .settings import FLAT_RETURN_BAND, FULL_CONFIDENCE_MOVE


@dataclass(frozen=True)
class Signal:
    direction: str
    confidence: float
    expected_return: float


def direction_label(last_price: float, value: float, band: float = FLAT_RETURN_BAND) -> str:
    change = _change(last_price, value)
    if abs(change) < band:
        return "flat"
    if change > 0:
        return "up"
    return "down"


def directional_signal(
    last_price: float,
    median: float,
    low: float,
    high: float,
    *,
    band: float = FLAT_RETURN_BAND,
) -> Signal:
    """Map the horizon-end median to up, down, or flat.

    A move smaller than `band` (0.2% by default) is flat. Confidence grows with
    the size of the move and is halved when the 10%–90% band still contains the
    last price. Nothing here sends an order.
    """
    change = _change(last_price, median)
    direction = direction_label(last_price, median, band)
    if direction == "flat":
        confidence = 1.0 - abs(change) / band if band else 1.0
    else:
        confidence = min(1.0, abs(change) / FULL_CONFIDENCE_MOVE)
        if low < last_price < high:
            confidence *= 0.5
    confidence = min(1.0, max(0.0, confidence))
    return Signal(direction, confidence, change)


def _change(last_price: float, value: float) -> float:
    if not math.isfinite(last_price) or not math.isfinite(value) or last_price <= 0 or value <= 0:
        raise ForecastError("Signal prices must be finite and positive.")
    return value / last_price - 1.0
