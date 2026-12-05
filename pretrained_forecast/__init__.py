"""Read-only pretrained time-series forecasts.

Importing this package does not download or load a model, and nothing here
places an order.
"""
from __future__ import annotations

from .errors import ForecastDependencyError, ForecastDisabledError, ForecastError
from .forecast import forecast, parse_prices, reset_adapters
from .settings import CHRONOS_MODEL_ID, CHRONOS_REVISION, DISCLAIMER, FUTURE_MODEL, is_enabled
from .signals import directional_signal

__all__ = [
    "CHRONOS_MODEL_ID",
    "CHRONOS_REVISION",
    "DISCLAIMER",
    "FUTURE_MODEL",
    "ForecastDependencyError",
    "ForecastDisabledError",
    "ForecastError",
    "directional_signal",
    "forecast",
    "is_enabled",
    "parse_prices",
    "reset_adapters",
]
