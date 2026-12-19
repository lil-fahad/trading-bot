"""Auditable registry for candidate time-series foundation models."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Optional

@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo_id: str
    family: str
    finance_native: bool
    training_scope: str
    training_cutoff: Optional[str]
    license: str
    parameters_m: Optional[float]
    weight_size_mb: Optional[float]
    runtime: str
    adapter_status: str
    notes: str

    def as_dict(self) -> dict:
        return asdict(self)

# Revisions are resolved to immutable Hub commit SHAs on first download and
# persisted locally. The package never loads from a mutable "main" revision.
MODEL_REGISTRY = {
    "fintext-chronos-small-us-2023": ModelSpec(
        "fintext-chronos-small-us-2023", "FinText/Chronos_Small_2023_US",
        "chronos", True, "US daily excess returns", "2023-12-31",
        "apache-2.0", 46.2, 185.0, "chronos-forecasting", "implemented",
        "Primary finance-native candidate. Feed return series, not price levels."
    ),
    "fintext-timesfm-20m-us-2023": ModelSpec(
        "fintext-timesfm-20m-us-2023", "FinText/TimesFM_20M_2023_US",
        "timesfm-hf", True, "US daily excess returns", "2023-12-31",
        "apache-2.0", 19.8, None, "transformers", "metadata-only",
        "High-priority small challenger. Runtime withheld until HF output contract is validated."
    ),
    "chronos-3-tiny": ModelSpec(
        "chronos-3-tiny", "amazon/chronos-3-tiny", "chronos3", False,
        "General time-series pretraining", None, "apache-2.0",
        24.7, 49.5, "chronos-forecasting", "implemented",
        "General-purpose challenger; audit TRAINING_DATA.md and establish a clean evaluation cutoff before scoring."
    ),
    "chronos-3-small": ModelSpec(
        "chronos-3-small", "amazon/chronos-3-small", "chronos3", False,
        "General time-series pretraining", "2025-03-30", "apache-2.0",
        None, 311.0, "chronos-forecasting", "implemented",
        "Larger general-purpose challenger; audit training-data dates before defining a clean holdout."
    ),
    "granite-ttm-r2": ModelSpec(
        "granite-ttm-r2", "ibm-granite/granite-timeseries-ttm-r2",
        "granite-ttm", False, "General multivariate time series", None,
        "apache-2.0", None, None, "granite-tsfm", "existing-project-adapter",
        "Existing project challenger; retain as a baseline, not a presumed winner."
    ),
}

def list_models(*, finance_native: bool | None = None, implemented_only: bool = False) -> list[ModelSpec]:
    items = list(MODEL_REGISTRY.values())
    if finance_native is not None:
        items = [item for item in items if item.finance_native is finance_native]
    if implemented_only:
        items = [item for item in items if item.adapter_status == "implemented"]
    return items

def get_model(key: str) -> ModelSpec:
    try:
        return MODEL_REGISTRY[key]
    except KeyError:
        raise KeyError(f"Unknown finance model {key!r}; available: {', '.join(MODEL_REGISTRY)}") from None
