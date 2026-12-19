"""Causal price-to-return transforms for finance-native TSFMs."""
from __future__ import annotations
import math
from collections.abc import Sequence

def _positive_finite(values: Sequence[float], name: str) -> list[float]:
    result = [float(value) for value in values]
    if len(result) < 2:
        raise ValueError(f"{name} needs at least two observations.")
    if any(not math.isfinite(value) or value <= 0 for value in result):
        raise ValueError(f"{name} must contain only finite positive values.")
    return result

def prices_to_simple_returns(prices: Sequence[float]) -> list[float]:
    """Return simple close-to-close returns; no future observations are used."""
    values = _positive_finite(prices, "prices")
    return [values[index] / values[index - 1] - 1.0 for index in range(1, len(values))]

def compound_returns(returns: Sequence[float]) -> float:
    """Compound a sequence of simple returns into one holding-period return."""
    values = [float(value) for value in returns]
    if not values:
        raise ValueError("returns must not be empty.")
    if any(not math.isfinite(value) or value <= -1.0 for value in values):
        raise ValueError("returns must be finite and greater than -100%.")
    factor = 1.0
    for value in values:
        factor *= 1.0 + value
    return factor - 1.0

def prices_to_excess_returns(prices: Sequence[float], risk_free_returns: Sequence[float]) -> list[float]:
    """Convert split-adjusted closes to daily returns relative to aligned risk-free returns."""
    stock_returns = prices_to_simple_returns(prices)
    rf = [float(value) for value in risk_free_returns]
    if len(rf) != len(stock_returns):
        raise ValueError("risk_free_returns must align one-for-one with daily stock returns.")
    if any(not math.isfinite(value) or value <= -1.0 for value in rf):
        raise ValueError("risk-free returns must be finite and greater than -100%.")
    return [(1.0 + stock) / (1.0 + risk_free) - 1.0
            for stock, risk_free in zip(stock_returns, rf)]
