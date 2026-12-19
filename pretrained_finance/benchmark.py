"""Comparable total-return and excess-return transforms for pretrained benchmarks."""
from __future__ import annotations

import math


def daily_total_returns(closes: list[float], dividends: list[float] | None = None) -> list[float]:
    """Return close-to-close simple total returns; dividend[i] is paid on bar i."""
    prices = [float(value) for value in closes]
    cash = [0.0] * len(prices) if dividends is None else [float(value) for value in dividends]
    if len(prices) < 2 or len(cash) != len(prices):
        raise ValueError("prices and dividends must align and contain at least two prices")
    if any(not math.isfinite(value) or value <= 0 for value in prices):
        raise ValueError("prices must be finite and positive")
    if any(not math.isfinite(value) or value < 0 for value in cash):
        raise ValueError("dividends must be finite and non-negative")
    returns = [(prices[index] + cash[index]) / prices[index - 1] - 1.0
               for index in range(1, len(prices))]
    if any(not math.isfinite(value) or value <= -1.0 for value in returns):
        raise ValueError("total returns must be finite and greater than -100%")
    return returns


def daily_excess_returns(
    asset_returns: list[float], risk_free_returns: list[float]
) -> list[float]:
    """Compute relative simple excess returns with date-aligned risk-free returns."""
    assets = [float(value) for value in asset_returns]
    risk_free = [float(value) for value in risk_free_returns]
    if len(assets) != len(risk_free):
        raise ValueError("asset and risk-free returns must align one-for-one")
    if any(not math.isfinite(value) or value <= -1.0 for value in assets + risk_free):
        raise ValueError("returns must be finite and greater than -100%")
    return [(1.0 + asset) / (1.0 + rf) - 1.0 for asset, rf in zip(assets, risk_free)]


def compound_horizon_return(daily_returns: list[float]) -> float:
    """Compound a sequence of simple daily returns into one horizon return."""
    values = [float(value) for value in daily_returns]
    if not values or any(not math.isfinite(value) or value <= -1.0 for value in values):
        raise ValueError("daily returns must be non-empty, finite, and greater than -100%")
    factor = 1.0
    for value in values:
        factor *= 1.0 + value
    return factor - 1.0
