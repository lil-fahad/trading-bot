"""Causal feature engineering and pooled multi-symbol supervised samples."""
from __future__ import annotations

from dataclasses import dataclass
import math
import statistics

FEATURE_NAMES = (
    "return_1", "return_2", "return_5", "return_10", "return_20", "return_60",
    "volatility_5", "volatility_20", "volatility_60",
    "trend_10", "trend_20", "trend_50", "rsi_14", "macd_hist_pct",
    "bollinger_percent_b_20", "volume_zscore_20", "volume_ratio_5",
    "drawdown_20", "up_fraction_20", "momentum_acceleration",
    "market_return_5", "market_return_20", "market_return_60",
    "relative_return_5", "relative_return_20", "relative_return_60",
    "market_volatility_20", "relative_volatility_20", "market_trend_20", "market_drawdown_20",
)


@dataclass(frozen=True)
class PanelSample:
    symbol: str
    as_of: str
    label_end: str
    origin_index: int
    features: tuple[float, ...]
    target_return: float
    direction: int


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def _ema(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    result = [values[0]]
    for value in values[1:]:
        result.append(alpha * value + (1.0 - alpha) * result[-1])
    return result


def _rsi(values: list[float], period: int = 14) -> float:
    if len(values) <= period:
        return 50.0
    deltas = [values[index] - values[index - 1] for index in range(1, len(values))]
    recent = deltas[-period:]
    gain = _mean([max(item, 0.0) for item in recent])
    loss = _mean([max(-item, 0.0) for item in recent])
    if loss == 0.0:
        return 100.0 if gain > 0.0 else 50.0
    return 100.0 - 100.0 / (1.0 + gain / loss)


def feature_vector(
    closes: list[float],
    volumes: list[float | None] | None = None,
    market_closes: list[float] | None = None,
) -> tuple[float, ...]:
    """Build one feature row using only the supplied history through its final bar."""
    prices = [float(value) for value in closes]
    if len(prices) < 61 or any(not math.isfinite(value) or value <= 0 for value in prices):
        raise ValueError("feature history needs at least 61 finite positive closes")
    if volumes is None:
        volume_values: list[float | None] = [None] * len(prices)
    else:
        if len(volumes) != len(prices):
            raise ValueError("volume and close histories must have equal lengths")
        volume_values = [None if value is None else float(value) for value in volumes]
        if any(value is not None and (not math.isfinite(value) or value < 0) for value in volume_values):
            raise ValueError("volume values must be finite and non-negative")

    market_prices = prices if market_closes is None else [float(value) for value in market_closes]
    if len(market_prices) != len(prices) or any(not math.isfinite(value) or value <= 0 for value in market_prices):
        raise ValueError("market benchmark history must align with closes and be finite and positive")
    last = prices[-1]
    market_last = market_prices[-1]
    returns = [prices[index] / prices[index - 1] - 1.0 for index in range(1, len(prices))]
    log_returns = [math.log(prices[index] / prices[index - 1]) for index in range(1, len(prices))]
    market_log_returns = [math.log(market_prices[index] / market_prices[index - 1]) for index in range(1, len(market_prices))]
    def ret(lag: int) -> float:
        return last / prices[-1 - lag] - 1.0
    def volatility(window: int) -> float:
        return _std(log_returns[-window:])
    def trend(window: int) -> float:
        return last / _mean(prices[-window:]) - 1.0
    def market_ret(lag: int) -> float:
        return market_last / market_prices[-1 - lag] - 1.0

    fast = _ema(prices, 12)
    slow = _ema(prices, 26)
    macd_line = [a - b for a, b in zip(fast, slow)]
    macd_signal = _ema(macd_line, 9)
    macd_hist_pct = (macd_line[-1] - macd_signal[-1]) / last

    recent20 = prices[-20:]
    mid = _mean(recent20)
    band_width = 2.0 * _std(recent20)
    percent_b = 0.5 if band_width == 0 else (last - (mid - band_width)) / (2.0 * band_width)

    recent_volume = [value for value in volume_values[-20:] if value is not None]
    if len(recent_volume) >= 2:
        log_volume = [math.log1p(value) for value in recent_volume]
        volume_std = _std(log_volume)
        volume_z = 0.0 if volume_std == 0 else (log_volume[-1] - _mean(log_volume)) / volume_std
    else:
        volume_z = 0.0
    last5_volume = [value for value in volume_values[-5:] if value is not None]
    volume_ratio = 0.0
    if last5_volume and _mean(last5_volume) > 0 and volume_values[-1] is not None:
        volume_ratio = volume_values[-1] / _mean(last5_volume) - 1.0

    peak20 = max(recent20)
    market_vol20 = _std(market_log_returns[-20:])
    relative_vol20 = 0.0 if market_vol20 == 0 else volatility(20) / market_vol20 - 1.0
    market_recent20 = market_prices[-20:]
    market_trend20 = market_last / _mean(market_recent20) - 1.0
    market_drawdown20 = market_last / max(market_recent20) - 1.0
    up_fraction = sum(1 for value in returns[-20:] if value > 0) / min(20, len(returns))
    values = (
        ret(1), ret(2), ret(5), ret(10), ret(20), ret(60),
        volatility(5), volatility(20), volatility(60),
        trend(10), trend(20), trend(50), _rsi(prices[-15:]) / 100.0,
        macd_hist_pct, percent_b, volume_z, volume_ratio,
        last / peak20 - 1.0, up_fraction, ret(5) - ret(20) / 4.0,
        market_ret(5), market_ret(20), market_ret(60),
        ret(5) - market_ret(5), ret(20) - market_ret(20), ret(60) - market_ret(60),
        market_vol20, relative_vol20, market_trend20, market_drawdown20,
    )
    if len(values) != len(FEATURE_NAMES) or any(not math.isfinite(value) for value in values):
        raise ValueError("feature engineering produced a non-finite or malformed row")
    return tuple(float(value) for value in values)


def build_symbol_samples(
    symbol: str,
    dates: list[str],
    closes: list[float],
    volumes: list[float | None] | None = None,
    *,
    dividends: list[float] | None = None,
    market_closes: list[float] | None = None,
    horizon: int = 5,
    min_context: int = 60,
) -> list[PanelSample]:
    """Create daily samples; labels are forward total returns including cash dividends."""
    ticker = str(symbol).strip().upper()
    if not ticker:
        raise ValueError("symbol is required")
    if horizon < 1 or min_context < 60:
        raise ValueError("horizon must be positive and min_context at least 60")
    if len(dates) != len(closes) or len(dates) < min_context + horizon:
        raise ValueError("dates and closes must align and contain enough history")
    if any(left >= right for left, right in zip(dates, dates[1:])):
        raise ValueError("dates must be strictly increasing")
    prices = [float(value) for value in closes]
    if any(not math.isfinite(value) or value <= 0 for value in prices):
        raise ValueError("closes must be finite and positive")
    volume_values = [None] * len(prices) if volumes is None else list(volumes)
    dividend_values = [0.0] * len(prices) if dividends is None else [float(value) for value in dividends]
    market_values = prices if market_closes is None else [float(value) for value in market_closes]
    if len(volume_values) != len(prices) or len(dividend_values) != len(prices) or len(market_values) != len(prices):
        raise ValueError("dates, closes, volumes, dividends, and benchmark closes must align")
    if any(not math.isfinite(value) or value <= 0 for value in market_values):
        raise ValueError("benchmark closes must be finite and positive")
    if any(not math.isfinite(value) or value < 0 for value in dividend_values):
        raise ValueError("dividends must be finite and non-negative")

    samples = []
    for origin in range(min_context, len(prices) - horizon):
        features = feature_vector(prices[: origin + 1], volume_values[: origin + 1], market_values[: origin + 1])
        total_return_factor = 1.0
        for index in range(origin + 1, origin + horizon + 1):
            total_return_factor *= (prices[index] + dividend_values[index]) / prices[index - 1]
        target = total_return_factor - 1.0
        if not math.isfinite(target):
            raise ValueError("forward return label is not finite")
        samples.append(PanelSample(
            symbol=ticker,
            as_of=str(dates[origin]),
            label_end=str(dates[origin + horizon]),
            origin_index=origin,
            features=features,
            target_return=float(target),
            direction=int(target > 0.0),
        ))
    return samples
