"""Errors for the read-only forecast package."""
from __future__ import annotations


class ForecastError(ValueError):
    """A forecast could not be produced. No trade is attempted."""


class ForecastDisabledError(ForecastError):
    """The feature flag is off, so the model is not loaded."""


class ForecastDependencyError(ForecastError):
    """An optional model library or local weight file is missing."""
