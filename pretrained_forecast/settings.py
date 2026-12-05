"""Pinned model ids. Importing this module does not download weights."""
from __future__ import annotations

import os
from collections.abc import Mapping

from .errors import ForecastError

# amazon/chronos-bolt-tiny, Apache-2.0, Hub commit a0e552de (2025-11-21).
# 8,652,672 parameters, 34,622,352-byte fp32 safetensors file (about 33 MB).
CHRONOS_MODEL_ID = "amazon/chronos-bolt-tiny"
CHRONOS_REVISION = "a0e552de83495b5c28c14c71c374f3e33280b340"

# google/timesfm-2.5-200m-pytorch, Apache-2.0, Hub commit 1d952420 (2025-10-02).
# Safetensors lists 231,289,280 fp32 parameters (about 880 MB of weights).
# The Hub storage figure is about 1.8 GB. This does not fit a 1 GB RAM host.
TIMESFM_MODEL_ID = "google/timesfm-2.5-200m-pytorch"
TIMESFM_REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"

MODEL_CHOICES = ("chronos-bolt-tiny", "timesfm-2.5")
DEVICE_CHOICES = ("cpu", "cuda", "mps", "auto")
DEFAULT_MODEL = "chronos-bolt-tiny"
DEFAULT_DEVICE = "cpu"
DEFAULT_CACHE_DIR = "models/pretrained"

MIN_PRICES = 8
MAX_PRICES = 10000
MAX_CONTEXT = 512
MAX_HORIZON = 64
QUANTILE_LEVELS = (0.1, 0.5, 0.9)
FLAT_RETURN_BAND = 0.002
FULL_CONFIDENCE_MOVE = 0.02

DISCLAIMER = (
    "Not financial advice. This is a read-only forecast and does not place a trade."
)

# Documented only. No TFT checkpoint or trainer is bundled.
FUTURE_MODEL = "Temporal Fusion Transformer"


def is_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Default is off. An empty value is off. Any other token is an error."""
    source = os.environ if env is None else env
    raw = source.get("PRETRAINED_FORECAST_ENABLED")
    if raw is None or str(raw).strip() == "":
        return False
    value = str(raw).strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ForecastError("PRETRAINED_FORECAST_ENABLED must be true or false.")


def selected_model(env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    value = str(source.get("PRETRAINED_FORECAST_MODEL", DEFAULT_MODEL)).strip() or DEFAULT_MODEL
    if value not in MODEL_CHOICES:
        raise ForecastError("PRETRAINED_FORECAST_MODEL must be chronos-bolt-tiny or timesfm-2.5.")
    return value


def selected_device(env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    value = str(source.get("PRETRAINED_FORECAST_DEVICE", DEFAULT_DEVICE)).strip() or DEFAULT_DEVICE
    if value not in DEVICE_CHOICES:
        raise ForecastError("PRETRAINED_FORECAST_DEVICE must be cpu, cuda, mps or auto.")
    return value
