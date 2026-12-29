"""Non-overlapping rolling-origin evaluation for return-forecast models."""
from __future__ import annotations
import math
from collections.abc import Callable, Sequence
from .data import compound_returns

def evaluate_walk_forward(returns: Sequence[float], *, horizon: int, min_context: int = 512,
                          predictor: Callable[[list[float], int], Sequence[float]],
                          step: int | None = None, start_index: int | None = None) -> dict:
    """Score cumulative horizon returns. Zero-return is a mandatory baseline."""
    values = [float(value) for value in returns]
    if any(not math.isfinite(value) or value <= -1.0 for value in values):
        raise ValueError("returns must be finite and greater than -100%.")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer.")
    if type(min_context) is not int or min_context < 2:
        raise ValueError("min_context must be an integer of at least 2.")
    stride = horizon if step is None else step
    if type(stride) is not int or stride < 1:
        raise ValueError("step must be a positive integer.")
    first_origin = min_context if start_index is None else start_index
    if type(first_origin) is not int or first_origin < min_context:
        raise ValueError("start_index must be an integer greater than or equal to min_context.")
    rows = []
    origin = first_origin
    while origin + horizon <= len(values):
        predicted_path = [float(item) for item in predictor(values[:origin], horizon)]
        if len(predicted_path) != horizon:
            raise ValueError("predictor returned the wrong forecast horizon.")
        if any(not math.isfinite(item) or item <= -1.0 for item in predicted_path):
            raise ValueError("predictor returned an invalid simple return.")
        actual = compound_returns(values[origin:origin + horizon])
        predicted = compound_returns(predicted_path)
        rows.append({
            "origin": origin, "actual_return": actual, "predicted_return": predicted,
            "zero_baseline_return": 0.0, "absolute_error": abs(predicted - actual),
            "zero_baseline_absolute_error": abs(actual),
            "direction_hit": (predicted > 0) == (actual > 0),
        })
        origin += stride
    if not rows:
        return {"n": 0, "mae": None, "zero_baseline_mae": None,
                "direction_accuracy": None, "rows": []}
    mae = sum(row["absolute_error"] for row in rows) / len(rows)
    baseline_mae = sum(row["zero_baseline_absolute_error"] for row in rows) / len(rows)
    return {
        "n": len(rows), "mae": mae, "zero_baseline_mae": baseline_mae,
        "mae_improvement_vs_zero": baseline_mae - mae,
        "rmse": math.sqrt(sum(row["absolute_error"] ** 2 for row in rows) / len(rows)),
        "zero_baseline_rmse": math.sqrt(sum(row["zero_baseline_absolute_error"] ** 2 for row in rows) / len(rows)),
        "direction_accuracy": sum(row["direction_hit"] for row in rows) / len(rows),
        "rows": rows, "overlap_policy": "non-overlapping" if stride >= horizon else "overlapping",
        "disclaimer": "Forecast metrics only; not a portfolio backtest or evidence of tradable alpha.",
    }


def direction_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict:
    """Score directional forecasts without treating a zero forecast as bearish.

    Zero predictions are abstentions: they reduce coverage and are excluded from
    selective direction accuracy. For balanced accuracy they count as missed
    predictions for the corresponding actual class.
    """
    actual_values = [float(value) for value in actual]
    predicted_values = [float(value) for value in predicted]
    if not actual_values or len(actual_values) != len(predicted_values):
        raise ValueError("actual and predicted must have the same non-zero length.")
    if any(not math.isfinite(value) for value in actual_values + predicted_values):
        raise ValueError("actual and predicted values must be finite.")

    actual_signs = [1 if value > 0 else -1 if value < 0 else 0 for value in actual_values]
    predicted_signs = [1 if value > 0 else -1 if value < 0 else 0 for value in predicted_values]
    directional = [(a, p) for a, p in zip(actual_signs, predicted_signs) if a != 0 and p != 0]
    actual_directional = [a for a in actual_signs if a != 0]
    positive_count = sum(sign > 0 for sign in actual_signs)
    negative_count = sum(sign < 0 for sign in actual_signs)
    true_positive = sum(a == 1 and p == 1 for a, p in zip(actual_signs, predicted_signs))
    true_negative = sum(a == -1 and p == -1 for a, p in zip(actual_signs, predicted_signs))
    positive_recall = true_positive / positive_count if positive_count else None
    negative_recall = true_negative / negative_count if negative_count else None
    balanced = (
        (positive_recall + negative_recall) / 2
        if directional and positive_recall is not None and negative_recall is not None else None
    )
    return {
        "direction_accuracy": (
            sum(a == p for a, p in directional) / len(directional) if directional else None
        ),
        "balanced_direction_accuracy": balanced,
        "directional_coverage": len(directional) / len(actual_values),
        "baseline_always_positive_accuracy": positive_count / len(actual_values),
        "baseline_always_negative_accuracy": negative_count / len(actual_values),
        "directional_forecasts": len(directional),
        "actual_directional_observations": len(actual_directional),
    }
