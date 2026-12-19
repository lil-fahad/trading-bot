"""Lazy adapter for the existing Chronos/TimesFM paper forecaster."""
from __future__ import annotations

from pathlib import Path

from ..contracts import ForecastOutput, MarketHistory
from ..errors import DataQualityError, FeatureDisabledError, OptionalDependencyError


class PretrainedForecastAdapter:
    """Wrap the existing paper forecaster without importing model SDKs at module import."""

    def __init__(
        self,
        *,
        model: str = "chronos-bolt-tiny",
        horizon: int = 5,
        cache_dir: str | Path = "models/pretrained",
        device: str = "cpu",
        enabled: bool = False,
        allow_download: bool = False,
        rebalance_every: int = 5,
        engine_factory=None,
    ) -> None:
        self.model = model
        self.horizon = horizon
        self.cache_dir = Path(cache_dir)
        self.device = device
        self.enabled = enabled
        self.allow_download = allow_download
        self.rebalance_every = rebalance_every
        self.engine_factory = engine_factory
        self._engines = {}

    def _engine(self, horizon: int, rebalance_every: int):
        if not self.enabled:
            raise FeatureDisabledError(
                "PRETRAINED_FORECAST_ENABLED is false; no model was loaded."
            )
        key = (horizon, rebalance_every)
        if key not in self._engines:
            if self.engine_factory is not None:
                self._engines[key] = self.engine_factory(horizon, rebalance_every)
            else:
                try:
                    from sim_portfolio.pretrained import PretrainedForecastForecaster
                except ImportError as exc:
                    raise OptionalDependencyError(
                        "Install requirements-sim.txt and requirements-pretrained.txt for model adapters."
                    ) from exc
                self._engines[key] = PretrainedForecastForecaster(
                    model=self.model,
                    horizon=horizon,
                    cache_dir=self.cache_dir,
                    device=self.device,
                    enabled=True,
                    allow_download=self.allow_download,
                    rebalance_every=rebalance_every,
                )
        return self._engines[key]

    @staticmethod
    def _price_bars(history: MarketHistory):
        try:
            from sim_portfolio.prices import PriceBar
        except ImportError as exc:
            raise OptionalDependencyError("Install requirements-sim.txt for the paper portfolio adapter.") from exc
        return [
            PriceBar(bar.session, bar.close, history.symbol)
            for bar in history.bars
        ]

    def predict(self, history: MarketHistory, horizon: int) -> ForecastOutput:
        engine = self._engine(horizon, 1)
        signal = engine.forecast(history.symbol, self._price_bars(history))
        if signal is None:
            raise DataQualityError("The pretrained adapter did not produce a valid forecast.")
        return ForecastOutput(
            model_id=str(signal.source),
            horizon=int(signal.horizon),
            direction=str(signal.direction),
            expected_return=signal.target_return,
            confidence=signal.confidence,
        )

    def forecast_with_horizon(self, symbol, price_bars, horizon: int):
        """Forecast with an explicit replay horizon while preserving cadence."""
        engine = self._engine(horizon, self.rebalance_every)
        return engine.forecast(symbol, price_bars)

    def forecast(self, symbol, price_bars):
        """Forecaster protocol consumed by SimulatedPortfolio.replay."""
        return self.forecast_with_horizon(symbol, price_bars, self.horizon)
