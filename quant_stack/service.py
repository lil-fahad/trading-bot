"""Synchronous Quant orchestration; API callers must run it off-loop."""
from __future__ import annotations

from time import monotonic

from .config import FeatureFlags
from .contracts import ForecastOutput, MarketHistory, QuantRunRequest, QuantRunResult
from .errors import DataQualityError, FeatureDisabledError, QuantStackError
from .ports import ForecastPort, MarketDataPort, PaperSimulationPort, TelemetryPort


class NullTelemetry:
    def emit(self, event: str, **fields: object) -> None:
        return None


class QuantRunService:
    def __init__(
        self,
        market_data: MarketDataPort,
        forecaster: ForecastPort,
        simulator: PaperSimulationPort | None = None,
        *,
        flags: FeatureFlags | None = None,
        telemetry: TelemetryPort | None = None,
    ) -> None:
        self.market_data = market_data
        self.forecaster = forecaster
        self.simulator = simulator
        self.flags = flags or FeatureFlags()
        self.telemetry = telemetry or NullTelemetry()

    def run(self, request: QuantRunRequest) -> QuantRunResult:
        if not self.flags.quant_stack_enabled:
            raise FeatureDisabledError("QUANT_STACK_ENABLED is false.")
        if request.mode == "paper" and not self.flags.quant_paper_enabled:
            raise FeatureDisabledError("QUANT_PAPER_ENABLED is false.")
        if request.mode == "paper" and self.simulator is None:
            raise FeatureDisabledError("No paper-simulation adapter is configured.")

        started = monotonic()
        self.telemetry.emit("quant.run.started", symbol=request.symbol, mode=request.mode)
        try:
            history = self.market_data.load(request)
            if not isinstance(history, MarketHistory):
                raise DataQualityError("Market-data adapter returned an invalid history contract.")
            if history.symbol != request.symbol:
                raise DataQualityError("Market-data adapter returned a different ticker.")
            if history.provenance.requested_start != request.start or history.provenance.requested_end != request.end:
                raise DataQualityError("Market-data provenance does not match the requested date range.")

            forecast = self.forecaster.predict(history, request.horizon)
            if not isinstance(forecast, ForecastOutput) or forecast.horizon != request.horizon:
                raise DataQualityError("Forecast adapter returned an invalid or mismatched forecast.")

            summary = {}
            if request.mode == "paper":
                summary = dict(self.simulator.replay(history, request, self.forecaster))

            result = QuantRunResult.create(request, history.provenance, forecast, summary)
            self.telemetry.emit(
                "quant.run.finished",
                run_id=result.run_id,
                symbol=request.symbol,
                mode=request.mode,
                provider=history.provenance.provider,
                row_count=history.provenance.row_count,
                model_id=forecast.model_id,
                horizon=request.horizon,
                duration_ms=round((monotonic() - started) * 1000, 2),
                status="success",
            )
            return result
        except Exception as exc:
            self.telemetry.emit(
                "quant.run.failed",
                symbol=request.symbol,
                mode=request.mode,
                duration_ms=round((monotonic() - started) * 1000, 2),
                status="failed",
                error_type=type(exc).__name__,
            )
            if isinstance(exc, QuantStackError):
                raise
            raise QuantStackError("Quant run failed; no execution was attempted.") from exc
