"""Optional IBM Granite TTM zero-shot challenger for daily equity closes.

This model is benchmark-only: it returns point forecasts and never creates orders.
Weights are loaded lazily and local-only unless the caller explicitly allows downloads.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

MODEL_ID = "ibm-granite/granite-timeseries-ttm-r2"
CONTEXT_LENGTH = 512
DEFAULT_PREDICTION_LENGTH = 96


def load_pipeline(cache_dir: Path, local_files_only: bool = True):
    try:
        import torch
        import pandas as pd
        from tsfm_public import TimeSeriesForecastingPipeline, TinyTimeMixerForPrediction
    except ImportError as exc:
        raise RuntimeError(
            "Granite TTM is optional; install requirements-granite-ttm.txt."
        ) from exc

    model = TinyTimeMixerForPrediction.from_pretrained(
        MODEL_ID,
        num_input_channels=1,
        cache_dir=str(cache_dir),
        local_files_only=local_files_only,
    )
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
    )
    return TimeSeriesForecastingPipeline(
        model,
        timestamp_column="timestamp",
        id_columns=[],
        target_columns=["close"],
        explode_forecasts=False,
        freq="B",
        device=device,
    )


class GraniteTTMPredictor:
    """Callable median-path predictor for the existing walk-forward evaluator."""

    def __init__(
        self,
        cache_dir: str | Path = "models/pretrained",
        *,
        local_files_only: bool = True,
        loader: Callable | None = None,
        pipeline=None,
        frame_factory: Callable[[list[float]], object] | None = None,
    ):
        self.cache_dir = Path(cache_dir)
        self.local_files_only = local_files_only
        self._loader = loader or load_pipeline
        self._pipeline = pipeline
        self._frame_factory = frame_factory

    def _ensure_pipeline(self):
        if self._pipeline is None:
            self._pipeline = self._loader(self.cache_dir, self.local_files_only)
        return self._pipeline

    def __call__(self, prices: list[float], horizon: int) -> list[float]:
        if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= DEFAULT_PREDICTION_LENGTH:
            raise ValueError("Granite TTM horizon must be between 1 and 96.")
        values = [float(value) for value in prices]
        if len(values) < 8 or any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("Granite TTM needs at least 8 positive finite closes.")
        context = values[-CONTEXT_LENGTH:]
        if self._frame_factory is not None:
            frame = self._frame_factory(context)
        else:
            try:
                import pandas as pd
            except ImportError as exc:
                raise RuntimeError("Install requirements-granite-ttm.txt.") from exc
            frame = pd.DataFrame({
                "timestamp": pd.bdate_range(end="2026-01-02", periods=len(context)),
                "close": context,
            })
        forecast_frame = self._ensure_pipeline()(frame)
        if not hasattr(forecast_frame, "columns"):
            raise ValueError("Granite TTM returned an unsupported forecast table.")
        candidates = ("close", "close_prediction", "close_forecast")
        column = next((name for name in candidates if name in forecast_frame.columns), None)
        if column is None or len(forecast_frame) == 0:
            raise ValueError("Granite TTM output did not contain a close forecast.")
        raw = forecast_frame.iloc[-1][column]
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        if isinstance(raw, (int, float)):
            result = [float(raw)]
        else:
            result = [float(value) for value in raw]
        if len(result) < horizon or any(not math.isfinite(value) or value <= 0 for value in result[:horizon]):
            raise ValueError("Granite TTM returned an invalid or short forecast.")
        return result[:horizon]
