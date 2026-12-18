"""Adapter over a Chronos-Bolt forecast module.

The module is used only when it can be imported. Otherwise the adapter is
disabled and the alert loop sends nothing. This file never loads a broker client.
"""
from __future__ import annotations

import importlib
import os
import re
from collections.abc import Callable, Sequence

from .errors import ForecasterDisabled, ForecasterError
from .logging import get_logger
from .protocol import Forecast, coerce_forecast

logger = get_logger("forecast_alerts.chronos")

DEFAULT_CHRONOS_MODULES = (
    "chronos_bolt",
    "telegram_bridge.chronos_bolt",
    "chronos_forecast",
)
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}(/[A-Za-z0-9][A-Za-z0-9._-]{0,80})?")
_CLASS_NAMES = ("ChronosBoltForecaster", "ChronosForecaster", "Forecaster")
ForecastFn = Callable[[Sequence[float], int], object]


class ChronosAdapter:
    """`forecast(prices, horizon)` against Chronos when that import succeeds."""

    def __init__(self, module_names: Sequence[str] = DEFAULT_CHRONOS_MODULES, *, probe_pipeline: bool = True):
        self._module_names = tuple(module_names)
        self._probe_pipeline = probe_pipeline
        self._forecast: ForecastFn | None = None
        self.source = ""
        self.disabled_reason = "Chronos module has not been checked."
        self._resolved = False

    def _resolve(self) -> None:
        if self._resolved:
            return
        self._resolved = True
        for name in self._module_names:
            bound = _bind_module(name)
            if bound is not None:
                self._forecast, self.source = bound
                self.disabled_reason = ""
                return
        if self._probe_pipeline:
            bound = _bind_bolt_pipeline()
            if bound is not None:
                self._forecast, self.source = bound
                self.disabled_reason = ""
                return
        self._forecast = None
        self.source = ""
        self.disabled_reason = "Chronos forecast module is not importable."

    @property
    def enabled(self) -> bool:
        self._resolve()
        return self._forecast is not None

    def forecast(self, prices: Sequence[float], horizon: int) -> Forecast:
        self._resolve()
        if self._forecast is None:
            raise ForecasterDisabled(self.disabled_reason)
        if type(horizon) is not int or horizon < 1:
            raise ForecasterError("Horizon must be a positive integer.")
        try:
            raw = self._forecast(prices, horizon)
        except ForecasterError:
            raise
        except Exception:
            logger.warning("Chronos forecast failed (%s).", self.source or "chronos")
            raise ForecasterError("Chronos forecast is unavailable.") from None
        return coerce_forecast(raw)


def _bind_module(name: str) -> tuple[ForecastFn, str] | None:
    try:
        module = importlib.import_module(name)
    except Exception:
        logger.debug("Chronos module %s is not importable.", name)
        return None
    forecast = getattr(module, "forecast", None)
    if callable(forecast):
        return forecast, name
    for attr in _CLASS_NAMES:
        cls = getattr(module, attr, None)
        if isinstance(cls, type) and callable(getattr(cls, "forecast", None)):
            def call(prices: Sequence[float], horizon: int, cls: type = cls) -> object:
                return cls().forecast(prices, horizon)
            return call, f"{name}.{attr}"
    factory = getattr(module, "build_forecaster", None)
    if callable(factory):
        def call(prices: Sequence[float], horizon: int, factory: Callable[[], object] = factory) -> object:
            impl = factory()
            return impl.forecast(prices, horizon)  # type: ignore[attr-defined]
        return call, f"{name}.build_forecaster"
    instance = getattr(module, "forecaster", None)
    method = getattr(instance, "forecast", None)
    if callable(method):
        return method, f"{name}.forecaster"
    return None


def _model_id() -> str:
    raw = os.environ.get("ALERTS_CHRONOS_MODEL", "amazon/chronos-bolt-small").strip()
    if not _MODEL_ID.fullmatch(raw):
        raise ForecasterError("ALERTS_CHRONOS_MODEL must be a plain Hugging Face model id.")
    return raw


def _bind_bolt_pipeline() -> tuple[ForecastFn, str] | None:
    try:
        chronos = importlib.import_module("chronos")
    except Exception:
        return None
    pipeline_cls = getattr(chronos, "ChronosBoltPipeline", None)
    if pipeline_cls is None:
        return None
    state: dict[str, object] = {"pipeline": None}

    def forecast(prices: Sequence[float], horizon: int) -> Forecast:
        pipeline = state["pipeline"]
        if pipeline is None:
            try:
                pipeline = pipeline_cls.from_pretrained(_model_id(), device_map="cpu")
            except Exception:
                raise ForecasterError("Chronos-Bolt weights are not available.") from None
            state["pipeline"] = pipeline
        return _forecast_with_pipeline(pipeline, prices, horizon)

    return forecast, "chronos.ChronosBoltPipeline"


def _forecast_with_pipeline(pipeline: object, prices: Sequence[float], horizon: int) -> Forecast:
    try:
        import torch
    except Exception:
        raise ForecasterError("Chronos-Bolt forecast is unavailable.") from None
    context = torch.tensor([float(price) for price in prices], dtype=torch.float32)
    levels = [0.1, 0.5, 0.9]
    try:
        predicted = pipeline.predict_quantiles(context=context, prediction_length=int(horizon), quantile_levels=levels)  # type: ignore[attr-defined]
    except Exception:
        raise ForecasterError("Chronos-Bolt forecast is unavailable.") from None
    quantiles = predicted[0] if isinstance(predicted, tuple) else predicted
    tensor = quantiles.detach().float().cpu()
    if tensor.ndim == 3:
        row = tensor[0, -1]
    elif tensor.ndim == 2:
        row = tensor[-1]
    else:
        raise ForecasterError("Chronos-Bolt forecast is unavailable.")
    values = [float(item) for item in row.tolist()]
    if len(values) != len(levels):
        raise ForecasterError("Chronos-Bolt forecast is unavailable.")
    mapping = {level: price for level, price in zip(levels, values)}
    return Forecast(median=mapping[0.5], quantiles=mapping)
