"""Compare forecast models after costs on a period none of them was tuned on.

Forecasting and scoring are separate steps. ``collect_forecasts`` asks a model
for one forecast per symbol and rebalance date, showing it only closes up to
that date. ``score`` turns those forecasts into signals, runs them through the
same paper engine as every other backtest here, and measures the result.

Nothing in this module reads the network or submits an order.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_DOWN
from typing import Callable, Iterable, Mapping, Sequence

from pretrained_forecast.settings import MIN_PRICES
from pretrained_forecast.signals import directional_signal

from .engine import SimConfig, simulate
from .errors import SimPortfolioError
from .metrics import max_drawdown
from .prices import PriceBar
from .signals import ForecastSignal

SESSIONS = 252
CONTEXT = 500


@dataclass(frozen=True)
class Prediction:
    """End-of-horizon price forecast with a 10%-90% band."""

    last: float
    median: float
    low: float
    high: float


@dataclass(frozen=True)
class Forecast:
    symbol: str
    as_of: date
    expected_return: float
    confidence: float


@dataclass(frozen=True)
class Rule:
    """When a forecast becomes a long position. Shorts are never opened."""

    name: str
    min_confidence: float
    threshold: float = 0.002


# ``runner_default`` is what scripts/run_real_market_backtest.py uses. Its
# confidence filter needs a forecast move of 1.4% whenever the band contains the
# last price, which mutes low-variance models, so ``direction_only`` drops it.
RULES = (Rule("runner_default", 0.35), Rule("direction_only", 0.0))
# The PR 24 ensemble has its own rule. Its export sets confidence to 0 unless that rule says long.
RESEARCH_RULES = (Rule("ensemble_own_rule", 1e-9, 1e-9),)

# ``None`` means the model could not produce a forecast; the date is scored as no position.
Predictor = Callable[[Sequence[PriceBar], int], "Prediction | None"]


def always_long(history: Sequence[PriceBar], steps: int) -> Prediction:
    """No forecast at all: long at every rebalance. Pays the same turnover as a model."""

    last = float(history[-1].close)
    return Prediction(last, last * 1.05, last * 1.01, last * 1.10)


def last_price(history: Sequence[PriceBar], steps: int) -> Prediction:
    """The naive forecast. It expects no move, so it never trades and stays in cash."""

    last = float(history[-1].close)
    return Prediction(last, last, last, last)


def momentum(history: Sequence[PriceBar], steps: int, lookback: int = 63) -> Prediction:
    """Long after a positive three-month return, otherwise out."""

    last = float(history[-1].close)
    if len(history) <= lookback or last <= float(history[-1 - lookback].close):
        return Prediction(last, last, last, last)
    return always_long(history, steps)


BASELINES: Mapping[str, Predictor] = {
    "naive_last_price": last_price,
    "always_long": always_long,
    "momentum_63d": momentum,
}


def group_bars(bars: Iterable[PriceBar]) -> dict[str, list[PriceBar]]:
    """Group by symbol and require identical sessions, so no symbol is scored on fewer days."""

    grouped: dict[str, list[PriceBar]] = {}
    for bar in bars:
        grouped.setdefault(bar.symbol, []).append(bar)
    if not grouped:
        raise SimPortfolioError("No prices were supplied.")
    for series in grouped.values():
        series.sort(key=lambda bar: bar.date)
    reference = [bar.date for bar in next(iter(grouped.values()))]
    for symbol, series in grouped.items():
        if [bar.date for bar in series] != reference:
            raise SimPortfolioError(f"{symbol} does not cover the same sessions as the other symbols.")
    return dict(sorted(grouped.items()))


def rebalance_indexes(length: int, first: int, every: int) -> range:
    """Forecast origins, counted from ``first`` so every symbol trades on the same dates."""

    return range(first, length, every)


def collect_forecasts(
    predictor: Predictor, series: Sequence[PriceBar], *, start: date, horizon: int, every: int
) -> list[Forecast]:
    """Forecast one symbol from ``start`` on. Each call sees only closes up to its own date."""

    first = next((index for index, bar in enumerate(series) if bar.date >= start), None)
    if first is None or first + 1 < MIN_PRICES:
        raise SimPortfolioError("Not enough history before the scoring period.")
    forecasts = []
    for index in rebalance_indexes(len(series), first, every):
        history = series[max(0, index + 1 - CONTEXT): index + 1]
        # Entry is the next close, so the holding period ends one step later.
        prediction = predictor(history, horizon + 1)
        if prediction is None:
            forecasts.append(Forecast(series[index].symbol, series[index].date, 0.0, 0.0))
            continue
        signal = directional_signal(prediction.last, prediction.median, prediction.low, prediction.high)
        forecasts.append(Forecast(series[index].symbol, series[index].date, signal.expected_return, signal.confidence))
    return forecasts


def failed_count(forecasts: Iterable[Forecast]) -> int:
    """Dates without a forecast. A real "no move" forecast has confidence 1, not 0."""

    return sum(item.expected_return == 0.0 and item.confidence == 0.0 for item in forecasts)


def to_signals(forecasts: Iterable[Forecast], rule: Rule, *, horizon: int, source: str) -> list[ForecastSignal]:
    signals = []
    for item in forecasts:
        is_long = item.expected_return >= rule.threshold and item.confidence >= rule.min_confidence
        signals.append(ForecastSignal(
            symbol=item.symbol,
            as_of=item.as_of,
            horizon=horizon,
            direction="long" if is_long and item.expected_return > 0 else "flat",
            source=source,
            signal_id=f"{item.symbol}-{item.as_of.isoformat()}",
        ))
    return signals


@dataclass(frozen=True)
class Score:
    returns: tuple[float, ...]
    benchmark: tuple[float, ...]
    summary: dict


def score(
    bars: Sequence[PriceBar],
    signals: Sequence[ForecastSignal],
    *,
    start: date,
    end: date,
    fee_bps: Decimal,
    slippage_bps: Decimal,
) -> Score:
    """Run one equal-weight, long-only paper portfolio over [start, end]."""

    window = [bar for bar in bars if start <= bar.date <= end]
    symbols = {bar.symbol for bar in window}
    if not symbols:
        raise SimPortfolioError("No prices in the scoring period.")
    config = SimConfig(
        starting_cash=Decimal("100000"),
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        fraction=(Decimal("1") / len(symbols)).quantize(Decimal("0.0001"), rounding=ROUND_DOWN),
    )
    result = simulate(config, window, [signal for signal in signals if start <= signal.as_of <= end])
    if len(result.marks) < 30:
        raise SimPortfolioError("The scoring period is shorter than 30 sessions.")
    equity = [mark.equity for mark in result.marks]
    returns = _returns(equity)
    benchmark = _returns([mark.benchmark_equity for mark in result.marks])
    hits = [item.hit for item in result.scores if item.hit is not None]
    summary = {
        **performance(returns),
        "trades": len(result.lots),
        "average_exposure": round(statistics.fmean(float(mark.gross / mark.equity) for mark in result.marks), 4),
        "long_hit_rate": round(sum(hits) / len(hits), 4) if hits else None,
    }
    return Score(tuple(returns), tuple(benchmark), summary)


def performance(returns: Sequence[float]) -> dict:
    curve = [1.0]
    for value in returns:
        curve.append(curve[-1] * (1.0 + value))
    return {
        "total_return": round(curve[-1] - 1.0, 4),
        "annual_return": round(curve[-1] ** (SESSIONS / len(returns)) - 1.0, 4),
        "annual_volatility": round(statistics.stdev(returns) * math.sqrt(SESSIONS), 4),
        "sharpe": _sharpe(returns),
        "max_drawdown": round(float(max_drawdown([Decimal(repr(value)) for value in curve])), 4),
    }


def excess_interval(
    returns: Sequence[float],
    reference: Sequence[float],
    *,
    equal_volatility: bool,
    block: int = 21,
    samples: int = 2000,
    seed: int = 7,
) -> dict | None:
    """Annualised mean daily excess over ``reference`` with a 95% block-bootstrap interval.

    ``equal_volatility`` rescales ``returns`` to the reference's volatility, so a
    strategy neither wins nor loses just by holding more cash. Returns ``None``
    when there is nothing to scale because the strategy never traded.
    """

    if len(returns) != len(reference) or len(returns) < 2 * block:
        raise SimPortfolioError("Excess return needs two aligned series of at least two blocks.")
    scale = 1.0
    if equal_volatility:
        own = statistics.stdev(returns)
        if own == 0:
            return None
        scale = statistics.stdev(reference) / own
    excess = [value * scale - other for value, other in zip(returns, reference)]
    count = len(excess)
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        drawn: list[float] = []
        while len(drawn) < count:
            begin = rng.randrange(count)
            drawn.extend(excess[(begin + offset) % count] for offset in range(block))
        means.append(statistics.fmean(drawn[:count]))
    means.sort()
    return {
        "mean": round(statistics.fmean(excess) * SESSIONS, 4),
        "low": round(means[int(0.025 * (samples - 1))] * SESSIONS, 4),
        "high": round(means[math.ceil(0.975 * (samples - 1))] * SESSIONS, 4),
    }


def choose_rule(validation: Mapping[str, dict]) -> str:
    """Pick the rule with the best validation Sharpe. Ties keep the earlier rule."""

    return max(validation, key=lambda name: validation[name]["sharpe"] if validation[name]["sharpe"] is not None else -math.inf)


def qualifies(summary: dict, versus_hold: dict | None, versus_always_long: dict | None) -> bool:
    """Paper-trading gate: a net profit and a clear margin over both passive alternatives."""

    return bool(
        summary["total_return"] > 0
        and versus_hold is not None and versus_hold["low"] > 0
        and versus_always_long is not None and versus_always_long["low"] > 0
    )


def _returns(equity: Sequence[Decimal]) -> list[float]:
    return [float(current / previous) - 1.0 for previous, current in zip(equity, equity[1:])]


def _sharpe(returns: Sequence[float]) -> float | None:
    deviation = statistics.stdev(returns)
    return round(statistics.fmean(returns) / deviation * math.sqrt(SESSIONS), 4) if deviation else None
