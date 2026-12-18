"""Ports that keep Quant orchestration independent from vendors and engines."""
from __future__ import annotations

from typing import Mapping, Protocol

from .contracts import ForecastOutput, MarketHistory, QuantRunRequest


class MarketDataPort(Protocol):
    def load(self, request: QuantRunRequest) -> MarketHistory: ...


class ForecastPort(Protocol):
    def predict(self, history: MarketHistory, horizon: int) -> ForecastOutput: ...


class PaperSimulationPort(Protocol):
    def replay(
        self,
        history: MarketHistory,
        request: QuantRunRequest,
        forecaster: ForecastPort,
    ) -> Mapping[str, object]: ...


class TelemetryPort(Protocol):
    def emit(self, event: str, **fields: object) -> None: ...
