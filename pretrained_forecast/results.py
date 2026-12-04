"""Forecast values returned to callers. This object never submits an order."""
from __future__ import annotations

from dataclasses import dataclass

from .settings import DISCLAIMER


@dataclass(frozen=True)
class ForecastResult:
    model_id: str
    revision: str
    horizon: int
    last_price: float
    quantile_levels: tuple[float, ...]
    quantiles: tuple[tuple[float, ...], ...]
    median: tuple[float, ...]
    signal: str
    confidence: float
    expected_return: float
    currency: str = "USD"
    disclaimer: str = DISCLAIMER

    def as_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "horizon": self.horizon,
            "last_price": self.last_price,
            "quantile_levels": list(self.quantile_levels),
            "quantiles": [list(row) for row in self.quantiles],
            "median": list(self.median),
            "signal": self.signal,
            "confidence": self.confidence,
            "expected_return": self.expected_return,
            "currency": self.currency,
            "disclaimer": self.disclaimer,
            "executed": False,
        }
