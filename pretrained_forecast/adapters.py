"""Lazy Chronos-Bolt and TimesFM adapters. Weights load on the first forecast."""
from __future__ import annotations

from pathlib import Path

from .errors import ForecastDependencyError, ForecastError
from .settings import (
    CHRONOS_MODEL_ID,
    CHRONOS_REVISION,
    MAX_CONTEXT,
    MAX_HORIZON,
    QUANTILE_LEVELS,
    TIMESFM_MODEL_ID,
    TIMESFM_REVISION,
)


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def chronos_load_kwargs(cache_dir: Path, device: str, local_files_only: bool) -> dict:
    return {
        "revision": CHRONOS_REVISION,
        "device_map": device,
        "cache_dir": str(cache_dir),
        "local_files_only": local_files_only,
    }


def timesfm_load_kwargs(cache_dir: Path, local_files_only: bool) -> dict:
    return {
        "revision": TIMESFM_REVISION,
        "cache_dir": str(cache_dir),
        "torch_compile": False,
        "force_download": False,
        "local_files_only": local_files_only,
    }


def load_chronos_pipeline(cache_dir: Path, device: str, local_files_only: bool = True):
    try:
        import torch
        from chronos import BaseChronosPipeline
    except ImportError as exc:
        raise ForecastDependencyError(
            "Chronos-Bolt is not installed. Install requirements-pretrained.txt on this host."
        ) from exc
    kwargs = chronos_load_kwargs(cache_dir, resolve_device(device), local_files_only)
    kwargs["torch_dtype"] = torch.float32
    return BaseChronosPipeline.from_pretrained(CHRONOS_MODEL_ID, **kwargs)


def load_timesfm_model(cache_dir: Path, device: str, local_files_only: bool = True):
    del device  # The 2.5 torch class selects its own device; we still refuse to compile.
    try:
        import timesfm
    except ImportError as exc:
        raise ForecastDependencyError(
            "TimesFM is not installed. Install requirements-timesfm.txt on a host with enough RAM."
        ) from exc
    kwargs = timesfm_load_kwargs(cache_dir, local_files_only)
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(TIMESFM_MODEL_ID, **kwargs)
    model.compile(timesfm.ForecastConfig(
        max_context=MAX_CONTEXT,
        max_horizon=MAX_HORIZON,
        normalize_inputs=True,
        per_core_batch_size=1,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=True,
        fix_quantile_crossing=True,
    ))
    model._pf_compiled = True
    return model


class ChronosBoltAdapter:
    name = "chronos-bolt"
    model_id = CHRONOS_MODEL_ID
    revision = CHRONOS_REVISION

    def __init__(self, cache_dir: Path, device: str = "cpu", pipeline=None, loader=None, local_files_only: bool = True):
        self.cache_dir = Path(cache_dir)
        self.device = device
        self._pipeline = pipeline
        self._loader = loader or load_chronos_pipeline
        self.local_files_only = local_files_only

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    def ensure(self):
        if self._pipeline is None:
            self._pipeline = self._loader(self.cache_dir, self.device, self.local_files_only)
        return self._pipeline

    def predict_rows(self, prices: list[float], horizon: int) -> tuple[list[list[float]], list[float]]:
        pipeline = self.ensure()
        quantiles, _mean = _call_chronos(pipeline, prices, horizon, QUANTILE_LEVELS)
        rows = _quantile_rows(quantiles)
        if len(rows) < horizon:
            raise ForecastError("Chronos-Bolt returned a short forecast.")
        rows = rows[:horizon]
        if any(len(row) < 3 for row in rows):
            raise ForecastError("Chronos-Bolt returned fewer than three quantiles.")
        chosen = [[row[0], row[1], row[2]] for row in rows]
        median = [row[1] for row in chosen]
        return chosen, median


class TimesFMAdapter:
    name = "timesfm"
    model_id = TIMESFM_MODEL_ID
    revision = TIMESFM_REVISION

    def __init__(self, cache_dir: Path, device: str = "cpu", model=None, loader=None, local_files_only: bool = True):
        self.cache_dir = Path(cache_dir)
        self.device = device
        self._model = model
        self._loader = loader or load_timesfm_model
        self.local_files_only = local_files_only
        self._compiled = bool(getattr(model, "_pf_compiled", False)) if model is not None else False

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def ensure(self):
        if self._model is None:
            self._model = self._loader(self.cache_dir, self.device, self.local_files_only)
            self._compiled = bool(getattr(self._model, "_pf_compiled", False))
        if not self._compiled and hasattr(self._model, "compile"):
            self._model.compile(_timesfm_config())
            self._compiled = True
        return self._model

    def predict_rows(self, prices: list[float], horizon: int) -> tuple[list[list[float]], list[float]]:
        model = self.ensure()
        point, quantiles = model.forecast(horizon=horizon, inputs=[_as_array(prices)])
        series = _point_series(point)
        grid = _quantile_rows(quantiles)
        if len(series) < horizon or len(grid) < horizon:
            raise ForecastError("TimesFM returned a short forecast.")
        chosen = []
        median = []
        for step in range(horizon):
            row = grid[step]
            if len(row) < 10:
                raise ForecastError("TimesFM quantiles must have mean plus nine levels.")
            mid = float(series[step])
            chosen.append([float(row[1]), mid, float(row[9])])
            median.append(mid)
        return chosen, median


def _timesfm_config():
    try:
        import timesfm
    except ImportError as exc:
        raise ForecastDependencyError(
            "TimesFM is not installed. Install requirements-timesfm.txt on a host with enough RAM."
        ) from exc
    return timesfm.ForecastConfig(
        max_context=MAX_CONTEXT,
        max_horizon=MAX_HORIZON,
        normalize_inputs=True,
        per_core_batch_size=1,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=True,
        fix_quantile_crossing=True,
    )


def _call_chronos(pipeline, prices: list[float], horizon: int, levels: tuple[float, ...]):
    context = prices
    try:
        import torch
        context = torch.tensor(prices, dtype=torch.float32)
    except ImportError:
        if not hasattr(pipeline, "predict_quantiles"):
            raise ForecastDependencyError(
                "Chronos-Bolt is not installed. Install requirements-pretrained.txt on this host."
            )
    if hasattr(pipeline, "predict_quantiles"):
        return pipeline.predict_quantiles(
            context=context,
            prediction_length=horizon,
            quantile_levels=list(levels),
        )
    raw = pipeline.predict(context, prediction_length=horizon)
    rows = _quantile_rows(raw)
    # Official Bolt checkpoints emit nine quantiles ordered 0.1 ... 0.9 on axis 1,
    # sometimes transposed to (quantiles, horizon). _quantile_rows handles the
    # batch form. A (9, horizon) tensor becomes nine rows, which we transpose.
    if rows and len(rows) != horizon and len(rows[0]) == horizon:
        rows = [[row[step] for row in rows] for step in range(horizon)]
    picked = []
    for row in rows[:horizon]:
        if len(row) < 9:
            raise ForecastError("Chronos-Bolt predict() did not return nine quantiles.")
        picked.append([row[0], row[4], row[8]])
    return picked, [row[1] for row in picked]


def _as_array(prices: list[float]):
    try:
        import numpy as np
        return np.asarray(prices, dtype="float32")
    except ImportError:
        return list(prices)


def _tolist(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value


def _point_series(value) -> list[float]:
    data = _tolist(value)
    if isinstance(data, list) and data and isinstance(data[0], list):
        data = data[0]
    return [float(item) for item in data]


def _quantile_rows(value) -> list[list[float]]:
    data = _tolist(value)
    if data and isinstance(data[0], list) and data[0] and isinstance(data[0][0], list):
        data = data[0]
    return [[float(item) for item in row] for row in data]
