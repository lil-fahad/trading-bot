"""Tiny linear residual on indicator features. Training uses pre-holdout rows only."""
from __future__ import annotations

from .indicators import covariates


def feature_vector(row: dict[str, float] | None) -> tuple[float, float, float] | None:
    if row is None:
        return None
    return (row["rsi"], row["macd_hist"], row["bb_percent_b"])


def fit_residual_head(samples: list[tuple[tuple[float, float, float], float]], steps: int = 20, lr: float = 0.05) -> tuple[float, float, float, float]:
    """SGD on bias + three features. Sample order is fixed, so the fit is deterministic."""
    weights = [0.0, 0.0, 0.0, 0.0]
    if steps < 0:
        raise ValueError("steps must be zero or positive.")
    for _ in range(steps):
        for features, residual in samples:
            pred = weights[0] + weights[1] * features[0] + weights[2] * features[1] + weights[3] * features[2]
            error = pred - residual
            weights[0] -= lr * error
            weights[1] -= lr * error * features[0]
            weights[2] -= lr * error * features[1]
            weights[3] -= lr * error * features[2]
    return tuple(weights)


def apply_residual(value: float, features: tuple[float, float, float] | None, weights: tuple[float, float, float, float]) -> float:
    if features is None:
        return value
    return value + weights[0] + weights[1] * features[0] + weights[2] * features[1] + weights[3] * features[2]


def context_features(prices: list[float]) -> tuple[float, float, float] | None:
    rows = covariates(prices)
    if not rows:
        return None
    return feature_vector(rows[-1])
