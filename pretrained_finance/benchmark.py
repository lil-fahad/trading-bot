"""Comparable total-return and excess-return transforms for pretrained benchmarks."""
from __future__ import annotations

import math


def date_cluster_bootstrap(
    forecast_rows: list[dict],
    model_names: list[str],
    *,
    baseline_name: str = "zero_excess",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """Estimate paired MAE improvement with a bootstrap over forecast-date clusters.

    All symbols forecast from the same origin date stay in one cluster, preserving
    cross-sectional dependence instead of treating each symbol/date row as IID.
    Positive improvement means lower MAE than the named baseline.
    """
    import random

    if not forecast_rows:
        raise ValueError("forecast_rows must not be empty")
    if type(n_bootstrap) is not int or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")
    names = tuple(dict.fromkeys(str(name) for name in model_names))
    if baseline_name not in names or len(names) < 2:
        raise ValueError("model_names must include the baseline and at least one candidate")

    clusters: dict[str, list[tuple[float, dict[str, float]]]] = {}
    for row in forecast_rows:
        day = str(row.get("origin_date", ""))
        if not day:
            raise ValueError("every forecast row must include origin_date")
        try:
            actual = float(row["actual_excess_return"])
            predictions = {name: float(row[name]) for name in names}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("every forecast row must contain finite actual and model returns") from exc
        if not math.isfinite(actual) or any(not math.isfinite(value) for value in predictions.values()):
            raise ValueError("forecast returns must be finite")
        clusters.setdefault(day, []).append((actual, predictions))
    if len(clusters) < 2:
        raise ValueError("at least two distinct forecast-date clusters are required")

    dates = sorted(clusters)
    def improvement(rows: list[tuple[float, dict[str, float]]], model: str) -> float:
        baseline_error = sum(abs(predictions[baseline_name] - actual) for actual, predictions in rows)
        model_error = sum(abs(predictions[model] - actual) for actual, predictions in rows)
        return (baseline_error - model_error) / len(rows)

    comparisons = {}
    rng = random.Random(seed)
    for model in names:
        if model == baseline_name:
            continue
        estimate = improvement([item for day in dates for item in clusters[day]], model)
        replicates = []
        for _ in range(n_bootstrap):
            sampled_dates = [rng.choice(dates) for _ in dates]
            sampled_rows = [item for day in sampled_dates for item in clusters[day]]
            replicates.append(improvement(sampled_rows, model))
        replicates.sort()
        lower_position = 0.025 * (n_bootstrap - 1)
        upper_position = 0.975 * (n_bootstrap - 1)
        def percentile(position: float) -> float:
            lower = int(math.floor(position))
            upper = int(math.ceil(position))
            fraction = position - lower
            return replicates[lower] * (1.0 - fraction) + replicates[upper] * fraction
        comparisons[model] = {
            "mae_improvement_vs_baseline": {
                "estimate": estimate,
                "ci_95": [percentile(lower_position), percentile(upper_position)],
            }
        }
    return {
        "method": "paired percentile bootstrap resampling forecast-origin date clusters",
        "baseline": baseline_name,
        "clusters": len(dates),
        "replicates": n_bootstrap,
        "confidence_level": 0.95,
        "comparisons": comparisons,
    }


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
