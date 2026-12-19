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
        raise ValueError(\"start_index must be an integer greater than or equal to min_context.\")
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
