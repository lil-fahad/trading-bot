"""Composition root for the optional Quant API; imports adapters only when invoked."""
from __future__ import annotations

from pathlib import Path

from .config import FeatureFlags
from .service import QuantRunService
from .telemetry import JsonLoggerTelemetry


def build_service(
    *,
    flags: FeatureFlags | None = None,
    ledger_dir: str | Path = "data/quant-ledgers",
    cache_dir: str | Path = "models/pretrained",
) -> QuantRunService:
    resolved = flags or FeatureFlags.from_env()
    try:
        from pretrained_forecast.settings import is_enabled
        from .adapters import PretrainedForecastAdapter, SimPortfolioPaperAdapter, YahooFinanceDailyAdapter
    except ImportError as exc:
        from .errors import OptionalDependencyError
        raise OptionalDependencyError(
            "Install the optional Quant adapter dependencies before composing the service."
        ) from exc

    forecaster = PretrainedForecastAdapter(
        cache_dir=cache_dir,
        enabled=is_enabled(),
        allow_download=False,
        rebalance_every=5,
    )
    return QuantRunService(
        YahooFinanceDailyAdapter(),
        forecaster,
        SimPortfolioPaperAdapter(ledger_dir),
        flags=resolved,
        telemetry=JsonLoggerTelemetry(),
    )
