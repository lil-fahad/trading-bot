"""Forecaster contract shared by the signal engine and the Chronos adapter.

`forecast(prices, horizon)` returns the horizon price median plus quantile prices.
This protocol does not place orders and does not talk to a broker.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol

from .errors import ForecasterError


@dataclass(frozen=True)
class Forecast:
    """Price forecast at a horizon.

    `median` and each quantile value are prices in the same units as the input
    series. `confidence`, when supplied, is in [0, 1]. Missing confidence is
    not treated as high confidence by the signal engine.
    """

    median: float
    quantiles: Mapping[float, float]
    confidence: float | None = None

    def __post_init__(self) -> None:
        try:
            median = float(self.median)
            quantiles = {float(level): float(price) for level, price in self.quantiles.items()}
        except (TypeError, ValueError) as exc:
            raise ForecasterError("Forecast median and quantiles must be numbers.") from None
        if not quantiles:
            raise ForecasterError("Forecast quantiles are required.")
        if not math.isfinite(median) or median <= 0:
            raise ForecasterError("Forecast median must be a positive finite price.")
        if any(not math.isfinite(level) or not 0.0 < level < 1.0 for level in quantiles):
            raise ForecasterError("Forecast quantile levels must be between 0 and 1.")
        if any(not math.isfinite(price) or price <= 0 for price in quantiles.values()):
            raise ForecasterError("Forecast quantile prices must be positive and finite.")
        confidence = self.confidence
        if confidence is not None:
            try:
                confidence = float(confidence)
            except (TypeError, ValueError):
                raise ForecasterError("Forecast confidence must be a number.") from None
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ForecasterError("Forecast confidence must be between 0 and 1.")
        object.__setattr__(self, "median", median)
        object.__setattr__(self, "quantiles", MappingProxyType(dict(sorted(quantiles.items()))))
        object.__setattr__(self, "confidence", confidence)


class Forecaster(Protocol):
    def forecast(self, prices: Sequence[float], horizon: int) -> Forecast:
        """Return the median price and quantile prices at `horizon` bars ahead."""


def coerce_forecast(value: object) -> Forecast:
    """Accept a Forecast, a mapping, a (median, quantiles) pair, or attributes."""
    if isinstance(value, Forecast):
        return value
    confidence = None
    if isinstance(value, tuple):
        if len(value) == 2:
            median, quantiles = value
        elif len(value) == 3:
            median, quantiles, confidence = value
        else:
            raise ForecasterError("Chronos forecast must be a median plus quantiles.")
        return Forecast(median=median, quantiles=_as_quantiles(quantiles), confidence=confidence)
    if isinstance(value, Mapping):
        if "median" not in value or "quantiles" not in value:
            raise ForecasterError("Chronos forecast must include median and quantiles.")
        return Forecast(median=value["median"], quantiles=_as_quantiles(value["quantiles"]),
                        confidence=value.get("confidence"))
    median = getattr(value, "median", None)
    quantiles = getattr(value, "quantiles", None)
    if median is None or quantiles is None:
        raise ForecasterError("Chronos forecast must include median and quantiles.")
    return Forecast(median=median, quantiles=_as_quantiles(quantiles),
                    confidence=getattr(value, "confidence", None))


def _as_quantiles(value: object) -> dict[float, float]:
    if isinstance(value, Mapping):
        return {float(level): float(price) for level, price in value.items()}
    try:
        pairs = list(value)  # type: ignore[arg-type]
    except TypeError:
        raise ForecasterError("Forecast quantiles must map a level to a price.") from None
    try:
        return {float(level): float(price) for level, price in pairs}
    except (TypeError, ValueError):
        raise ForecasterError("Forecast quantiles must map a level to a price.") from None
