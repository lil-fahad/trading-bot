"""Public forecast entry point. The model stays unloaded until this runs."""
from __future__ import annotations

import math
from pathlib import Path

from .adapters import ChronosBoltAdapter, TimesFMAdapter
from .errors import ForecastDisabledError, ForecastError
from .preprocess import clean_context
from .results import ForecastResult
from .settings import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DEVICE,
    DEVICE_CHOICES,
    DISCLAIMER,
    MAX_CONTEXT,
    MAX_HORIZON,
    MAX_PRICES,
    MIN_PRICES,
    MODEL_CHOICES,
    QUANTILE_LEVELS,
    is_enabled,
    selected_device,
    selected_model,
)
from .signals import directional_signal

_ADAPTERS: dict[tuple, object] = {}


def reset_adapters() -> None:
    _ADAPTERS.clear()


def validate_horizon(horizon: int) -> int:
    if type(horizon) is not int or isinstance(horizon, bool) or not 1 <= horizon <= MAX_HORIZON:
        raise ForecastError(f"horizon must be an integer from 1 to {MAX_HORIZON}.")
    return horizon


def validate_prices(prices) -> list[float]:
    if isinstance(prices, (str, bytes)) or not hasattr(prices, "__iter__"):
        raise ForecastError("prices must be a sequence of numbers.")
    values = [float(item) for item in prices]
    if len(values) < MIN_PRICES:
        raise ForecastError(f"Need at least {MIN_PRICES} positive prices.")
    if len(values) > MAX_PRICES:
        raise ForecastError(f"At most {MAX_PRICES} prices are accepted.")
    if any(not math.isfinite(item) or item <= 0 for item in values):
        raise ForecastError("Prices must be finite and positive.")
    return values


def parse_prices(text: str, default_horizon: int = 5) -> tuple[int, list[float]]:
    """Parse `h=5 100 100.2 ...` or a bare list of prices."""
    raw = str(text).replace(",", " ").strip()
    if not raw:
        raise ForecastError("Provide prices, for example: h=5 100 100.2 100.4 100.1 100.5 100.3 100.6 100.8")
    tokens = raw.split()
    horizon = default_horizon
    if tokens[0].lower().startswith("h=") or tokens[0].lower().startswith("h:"):
        horizon_text = tokens[0].split("=", 1)[-1] if "=" in tokens[0] else tokens[0][2:]
        if not horizon_text.isdigit():
            raise ForecastError("The horizon after h= must be a whole number.")
        horizon = int(horizon_text)
        tokens = tokens[1:]
    try:
        prices = [float(token) for token in tokens]
    except ValueError as exc:
        raise ForecastError("Every price must be a number.") from exc
    return validate_horizon(horizon), validate_prices(prices)


def forecast(
    prices,
    horizon: int = 5,
    *,
    model: str | None = None,
    cache_dir: str | Path | None = None,
    device: str | None = None,
    enabled: bool | None = None,
    pipeline=None,
    loader=None,
    clean: bool = True,
    local_files_only: bool = True,
) -> ForecastResult:
    """Return quantile rows, the median path, and a directional signal.

    The default flag is off. While it is off this function returns before any
    model library is imported. Pass `pipeline` in tests to skip the real loader.
    """
    if enabled is None:
        enabled = is_enabled()
    if not enabled:
        raise ForecastDisabledError(
            "PRETRAINED_FORECAST_ENABLED is false. No model was loaded and no trade was sent."
        )
    horizon = validate_horizon(horizon)
    values = validate_prices(prices)
    if clean:
        values = list(clean_context(values).prices)
    if len(values) > MAX_CONTEXT:
        values = values[-MAX_CONTEXT:]
    choice = model or selected_model()
    if choice not in MODEL_CHOICES:
        raise ForecastError("model must be chronos-bolt-tiny or timesfm-2.5.")
    resolved_device = device or selected_device() or DEFAULT_DEVICE
    if resolved_device not in DEVICE_CHOICES:
        raise ForecastError("device must be cpu, cuda, mps or auto.")
    cache = Path(cache_dir or DEFAULT_CACHE_DIR)
    adapter = _adapter(choice, cache, resolved_device, pipeline, loader, local_files_only)
    rows, median = adapter.predict_rows(values, horizon)
    _check_path(rows, median, horizon)
    signal = directional_signal(values[-1], median[-1], rows[-1][0], rows[-1][2])
    return ForecastResult(
        model_id=adapter.model_id,
        revision=adapter.revision,
        horizon=horizon,
        last_price=values[-1],
        quantile_levels=QUANTILE_LEVELS,
        quantiles=tuple(tuple(row) for row in rows),
        median=tuple(median),
        signal=signal.direction,
        confidence=signal.confidence,
        expected_return=signal.expected_return,
        disclaimer=DISCLAIMER,
    )


def _adapter(choice: str, cache: Path, device: str, pipeline, loader, local_files_only: bool):
    if pipeline is not None:
        if choice == "timesfm-2.5":
            return TimesFMAdapter(cache, device, model=pipeline, loader=loader, local_files_only=local_files_only)
        return ChronosBoltAdapter(cache, device, pipeline=pipeline, loader=loader, local_files_only=local_files_only)
    key = (choice, str(cache), device, local_files_only, id(loader) if loader is not None else None)
    cached = _ADAPTERS.get(key)
    if cached is None:
        if choice == "timesfm-2.5":
            cached = TimesFMAdapter(cache, device, loader=loader, local_files_only=local_files_only)
        else:
            cached = ChronosBoltAdapter(cache, device, loader=loader, local_files_only=local_files_only)
        _ADAPTERS[key] = cached
    return cached


def _check_path(rows: list[list[float]], median: list[float], horizon: int) -> None:
    if len(rows) != horizon or len(median) != horizon:
        raise ForecastError("The forecast shape does not match the horizon.")
    for row, mid in zip(rows, median):
        if len(row) != 3 or any(not math.isfinite(item) or item <= 0 for item in (*row, mid)):
            raise ForecastError("Forecast quantiles must be finite and positive.")
