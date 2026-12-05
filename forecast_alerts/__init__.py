"""Forecast Signal Alerts.

Real-time Telegram messages for forecast-based buy and sell candidates.
Messages go only to TELEGRAM_OWNER_CHAT_ID. ALERTS_ENABLED defaults to false.
"""
from __future__ import annotations

from .chronos import ChronosAdapter
from .config import AlertSettings, Thresholds
from .protocol import Forecast, Forecaster
from .scheduler import AlertLoop
from .signals import Signal, SignalEngine

MODULE_TITLE = "Forecast Signal Alerts"

__all__ = [
    "MODULE_TITLE",
    "AlertLoop",
    "AlertSettings",
    "ChronosAdapter",
    "Forecast",
    "Forecaster",
    "Signal",
    "SignalEngine",
    "Thresholds",
]
