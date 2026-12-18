"""Bridge pretrained forecasts into the existing walk-forward paper engine.

The adapter is opt-in and never submits orders. Pass it to
SimulatedPortfolio.replay to generate one signal from each historical
prefix, then let the simulator apply its configured fill, fee, and slippage
rules.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable, Sequence

from pretrained_forecast.settings import DEVICE_CHOICES, MAX_HORIZON, MIN_PRICES, MODEL_CHOICES

from .errors import SimPortfolioError
from .prices import PriceBar
from .signals import ForecastSignal

ForecastFunction = Callable[..., object]


def _decimal(value: object, field: str) -> Decimal:
    if isinstance(value, bool):
        raise SimPortfolioError(f"{field} must be a finite decimal.")
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise SimPortfolioError(f"{field} must be a finite decimal.") from None
    if not number.is_finite():
        raise SimPortfolioError(f"{field} must be a finite decimal.")
    return number


class PretrainedForecastForecaster:
    """Convert Chronos-Bolt Tiny or TimesFM outputs to paper-portfolio signals.

    For next-close execution, request one additional forecast step: the first
    future close is the entry, and the requested holding period runs from there.
    Model loading is disabled by default. allow_download is also false by
    default; enabling the model only uses locally cached weights unless the
    caller explicitly opts into downloads.
    """

    def __init__(
        self,
        *,
        model: str = "chronos-bolt-tiny",
        horizon: int = 5,
        threshold: Decimal | str | int = Decimal("0.002"),
        min_confidence: Decimal | str | int = Decimal("0"),
        cache_dir: str | Path = "models/pretrained",
        device: str = "cpu",
        enabled: bool = False,
        allow_download: bool = False,
        rebalance_every: int = 1,
        forecast_fn: ForecastFunction | None = None,
    ) -> None:
        if model not in MODEL_CHOICES:
            raise SimPortfolioError("model must be chronos-bolt-tiny or timesfm-2.5.")
        # next_close execution starts one session after the forecast origin, so
        # the model must predict one extra step to cover the requested holding period.
        if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon < MAX_HORIZON:
            raise SimPortfolioError(f"horizon must be an integer from 1 to {MAX_HORIZON - 1}.")
        if device not in DEVICE_CHOICES:
            raise SimPortfolioError("device must be cpu, cuda, mps or auto.")
        if not isinstance(enabled, bool) or not isinstance(allow_download, bool):
            raise SimPortfolioError("enabled and allow_download must be booleans.")
        if isinstance(rebalance_every, bool) or not isinstance(rebalance_every, int) or rebalance_every < 1:
            raise SimPortfolioError("rebalance_every must be a positive integer.")

        threshold_value = _decimal(threshold, "threshold")
        confidence_value = _decimal(min_confidence, "min_confidence")
        if threshold_value < 0 or threshold_value >= 1:
            raise SimPortfolioError("threshold must be from 0 up to, but not including, 1.")
        if not Decimal("0") <= confidence_value <= Decimal("1"):
            raise SimPortfolioError("min_confidence must be between 0 and 1.")

        self.model = model
        self.horizon = horizon
        self.threshold = threshold_value
        self.min_confidence = confidence_value
        self.cache_dir = Path(cache_dir)
        self.device = device
        self.enabled = enabled
        self.allow_download = allow_download
        self.rebalance_every = rebalance_every
        self._forecast_fn = forecast_fn

    def forecast(self, symbol: str, history: Sequence[PriceBar]) -> ForecastSignal | None:
        """Forecast from the supplied prefix only; return None when disabled/short."""
        if not self.enabled or len(history) < MIN_PRICES:
            return None
        if len(history) % self.rebalance_every:
            return None
        if any(not isinstance(bar, PriceBar) for bar in history):
            raise SimPortfolioError("history must contain PriceBar values.")
        if any(bar.symbol != symbol for bar in history):
            raise SimPortfolioError("history must contain bars for the requested symbol.")
        if any(left.date >= right.date for left, right in zip(history, history[1:])):
            raise SimPortfolioError("history must be strictly ordered by session date.")

        predict = self._forecast_fn
        if predict is None:
            from pretrained_forecast.forecast import forecast as predict

        # PriceBar.close is already split-adjusted but not dividend-adjusted.
        # Keep the observed provider series intact; split_ratio is provenance,
        # not another quantity/price adjustment to apply here.
        prices = [float(bar.close) for bar in history]
        prediction_horizon = self.horizon + 1
        result = predict(
            prices,
            prediction_horizon,
            model=self.model,
            cache_dir=self.cache_dir,
            device=self.device,
            enabled=True,
            local_files_only=not self.allow_download,
        )

        try:
            result_horizon = int(result.horizon)
            confidence = _decimal(result.confidence, "forecast confidence")
            expected_return = _decimal(result.expected_return, "forecast expected_return")
            model_id = str(result.model_id).strip()
            model_signal = str(result.signal).strip().lower()
        except (AttributeError, TypeError, ValueError):
            raise SimPortfolioError("The pretrained forecaster returned an invalid result.") from None

        if result_horizon != prediction_horizon:
            raise SimPortfolioError("The pretrained forecaster returned the wrong execution-adjusted horizon.")
        if not Decimal("0") <= confidence <= Decimal("1"):
            raise SimPortfolioError("Forecast confidence must be between 0 and 1.")
        if not model_id:
            raise SimPortfolioError("The pretrained forecaster returned an invalid model id.")
        if model_signal not in {"up", "down", "flat"}:
            raise SimPortfolioError("The pretrained forecaster returned an invalid direction.")

        if confidence < self.min_confidence or abs(expected_return) < self.threshold or model_signal == "flat":
            direction = "flat"
        elif model_signal == "up" and expected_return > 0:
            direction = "long"
        elif model_signal == "down" and expected_return < 0:
            direction = "short"
        else:
            raise SimPortfolioError("Forecast direction and expected return disagree.")

        return ForecastSignal(
            symbol=symbol,
            as_of=history[-1].date,
            horizon=self.horizon,
            direction=direction,
            source=self.model,
            confidence=confidence,
            target_return=expected_return,
        )
