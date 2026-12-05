"""Errors whose messages are safe to log. They never include tokens or chat secrets."""
from __future__ import annotations


class AlertError(Exception):
    """Base error for forecast signal alerts."""


class AlertConfigError(AlertError):
    """Configuration is missing or invalid."""


class AlertSafetyError(AlertError):
    """A requested action would leave the signals-only boundary."""


class ForecasterDisabled(AlertError):
    """No Chronos forecast implementation can be imported."""


class ForecasterError(AlertError):
    """A forecast could not be produced."""


class SignalInputError(AlertError):
    """Prices or a forecast are not usable for a signal."""
