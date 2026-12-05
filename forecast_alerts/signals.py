"""Buy and sell candidates from a median-plus-quantile forecast.

A candidate is a message-only signal. Nothing here submits, stages, or routes an order.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .config import Thresholds, normalize_symbol
from .errors import SignalInputError
from .protocol import Forecast


@dataclass(frozen=True)
class Signal:
    symbol: str
    side: str
    horizon: int
    last_price: float
    median_price: float
    expected_return: float
    lower_price: float
    upper_price: float
    confidence: float | None


def quantile_price(quantiles: Mapping[float, float], level: float, *, bound: str) -> float:
    items = sorted((float(key), float(price)) for key, price in quantiles.items())
    for key, price in items:
        if math.isclose(key, level, rel_tol=0.0, abs_tol=1e-9):
            return price
    if bound == "lower":
        below = [price for key, price in items if key <= level]
        return below[-1] if below else items[0][1]
    above = [price for key, price in items if key >= level]
    return above[0] if above else items[-1][1]


def _series(prices: Sequence[float]) -> list[float]:
    try:
        values = [float(price) for price in prices]
    except (TypeError, ValueError):
        raise SignalInputError("Prices must be positive finite numbers.") from None
    if len(values) < 2:
        raise SignalInputError("At least two prices are required.")
    if any(not math.isfinite(price) or price <= 0 for price in values):
        raise SignalInputError("Prices must be positive finite numbers.")
    return values


class SignalEngine:
    def __init__(self, thresholds: Thresholds | None = None):
        self.thresholds = thresholds or Thresholds()

    def evaluate(self, symbol: str, prices: Sequence[float], forecast: Forecast, *, horizon: int) -> Signal | None:
        symbol = normalize_symbol(symbol)
        if type(horizon) is not int or horizon < 1:
            raise SignalInputError("Horizon must be a positive integer.")
        if not isinstance(forecast, Forecast):
            raise SignalInputError("A Forecast with a median and quantiles is required.")
        series = _series(prices)
        last = series[-1]
        lower = quantile_price(forecast.quantiles, self.thresholds.low_quantile, bound="lower")
        upper = quantile_price(forecast.quantiles, self.thresholds.high_quantile, bound="upper")
        if lower > upper:
            raise SignalInputError("Forecast band is inverted.")
        expected = forecast.median / last - 1.0
        if not math.isfinite(expected):
            raise SignalInputError("Forecast return is not finite.")
        confidence = forecast.confidence
        confident = confidence is not None and confidence >= self.thresholds.min_confidence
        buy = expected > self.thresholds.buy_return and (lower > last or confident)
        sell = expected < -self.thresholds.sell_return and (upper < last or confident)
        if buy and sell:
            return None
        if not buy and not sell:
            return None
        return Signal(
            symbol=symbol,
            side="BUY" if buy else "SELL",
            horizon=horizon,
            last_price=last,
            median_price=forecast.median,
            expected_return=expected,
            lower_price=lower,
            upper_price=upper,
            confidence=confidence,
        )
