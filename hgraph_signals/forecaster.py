"""Optional HGraph gate for the existing walk-forward paper forecaster.

The wrapper implements sim_portfolio.Forecaster and leaves the underlying
forecast/model untouched. HGraph only decides whether a directional candidate
passes the configured return/confidence gates; the portfolio engine remains
responsible for sizing, fills, fees, slippage and P/L.
"""
from __future__ import annotations

from typing import Sequence

from hgraph.test import eval_node

from sim_portfolio.prices import PriceBar
from sim_portfolio.signals import ForecastSignal, Forecaster

from .graphs import forecast_candidate


class HGraphGatedForecaster:
    """Wrap a forecaster with an HGraph candidate gate for paper replay."""

    def __init__(
        self,
        forecaster: Forecaster,
        *,
        min_abs_return: float = 0.01,
        min_confidence: float = 0.70,
        allow_short: bool = False,
    ) -> None:
        if not callable(getattr(forecaster, "forecast", None)):
            raise TypeError("forecaster must implement forecast(symbol, history)")
        # Validate thresholds through graph wiring before any replay begins.
        eval_node(
            forecast_candidate,
            [0.0],
            [0.0],
            min_abs_return=min_abs_return,
            min_confidence=min_confidence,
            allow_short=allow_short,
        )
        self.forecaster = forecaster
        self.min_abs_return = min_abs_return
        self.min_confidence = min_confidence
        self.allow_short = allow_short

    def forecast(self, symbol: str, history: Sequence[PriceBar]) -> ForecastSignal | None:
        signal = self.forecaster.forecast(symbol, history)
        if signal is None or signal.direction == "flat":
            return None
        if signal.confidence is None or signal.target_return is None:
            return None

        candidate = eval_node(
            forecast_candidate,
            [float(signal.target_return)],
            [float(signal.confidence)],
            min_abs_return=self.min_abs_return,
            min_confidence=self.min_confidence,
            allow_short=self.allow_short,
        )
        expected_direction = {"BUY": "long", "SELL": "short"}.get(
            candidate[0] if candidate else None
        )
        if expected_direction is None or signal.direction != expected_direction:
            return None
        return signal
