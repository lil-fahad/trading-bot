"""Long-or-flat daily rules that plug into ``sim_portfolio`` as a Forecaster.

Each rule sees closes up to and including the signal session and returns
whether to be long. The simulator then fills at the next close.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import Protocol, Sequence

from sim_portfolio import ForecastSignal, PriceBar, SimPortfolioError
from sim_portfolio.market import sessions_in_year

_EPOCH_YEAR = 1990


class Rule(Protocol):
    name: str
    lookback: int  # closes needed before the rule may speak

    def is_long(self, closes: Sequence[float]) -> bool: ...


@dataclass(frozen=True)
class TrendEnsembleStrategy:
    """Time-series momentum, voted across several lookbacks.

    Each lookback votes long when its return, divided by the volatility
    expected over that span, exceeds ``min_score``. The majority wins, so no
    single lookback decides the position.
    """

    lookbacks: tuple[int, ...] = (63, 126, 252)
    min_score: float = 0.0
    name: str = "trend"

    @property
    def lookback(self) -> int:
        return max(self.lookbacks) + 1

    def is_long(self, closes: Sequence[float]) -> bool:
        window = closes[-self.lookback:]
        returns = [math.log(current / previous) for previous, current in zip(window, window[1:])]
        sigma = statistics.pstdev(returns)
        if sigma == 0:
            return False
        votes = sum(
            math.log(window[-1] / window[-1 - span]) / (sigma * math.sqrt(span)) > self.min_score
            for span in self.lookbacks
        )
        return votes * 2 > len(self.lookbacks)


@dataclass(frozen=True)
class MovingAverageStrategy:
    """Long while the close is above its long moving average."""

    period: int = 200
    name: str = "sma"

    @property
    def lookback(self) -> int:
        return self.period

    def is_long(self, closes: Sequence[float]) -> bool:
        return closes[-1] > statistics.fmean(closes[-self.period:])


@dataclass(frozen=True)
class PullbackStrategy:
    """Buy a short dip inside a long uptrend: RSI(2) oversold above the average."""

    period: int = 200
    oversold: float = 10.0
    name: str = "pullback"

    @property
    def lookback(self) -> int:
        return self.period

    def is_long(self, closes: Sequence[float]) -> bool:
        if closes[-1] <= statistics.fmean(closes[-self.period:]):
            return False
        moves = [closes[-2] - closes[-3], closes[-1] - closes[-2]]
        gain = sum(max(move, 0.0) for move in moves)
        loss = sum(max(-move, 0.0) for move in moves)
        if gain + loss == 0:
            return False
        return 100.0 * gain / (gain + loss) < self.oversold


class RuleForecaster:
    """Adapt a rule to the simulator's Forecaster interface.

    Rebalance dates are anchored to a fixed NYSE session count, not to the
    first row of the file. Adding older history therefore cannot move them, and
    a signal produced today matches the one a backtest would have produced.
    """

    def __init__(self, rule: Rule, *, horizon: int, rebalance_every: int | None = None) -> None:
        every = horizon if rebalance_every is None else rebalance_every
        for value, label in ((horizon, "horizon"), (every, "rebalance_every")):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 252:
                raise SimPortfolioError(f"{label} must be an integer from 1 to 252.")
        self.rule = rule
        self.horizon = horizon
        self.rebalance_every = every

    @property
    def source(self) -> str:
        return f"rule:{self.rule.name}:h{self.horizon}"

    def forecast(self, symbol: str, history: Sequence[PriceBar]) -> ForecastSignal | None:
        if len(history) < self.rule.lookback:
            return None
        as_of = history[-1].date
        if session_ordinal(as_of) % self.rebalance_every:
            return None
        closes = [float(bar.close) for bar in history[-self.rule.lookback:]]
        return ForecastSignal(
            symbol=symbol,
            as_of=as_of,
            horizon=self.horizon,
            direction="long" if self.rule.is_long(closes) else "flat",
            source=self.source,
        )


def session_ordinal(day: date) -> int:
    """Number of NYSE sessions since the start of 1990. Independent of any price file."""

    if day.year < _EPOCH_YEAR:
        raise SimPortfolioError(f"Strategy dates must be {_EPOCH_YEAR} or later.")
    try:
        return _sessions_before(day.year) + _positions(day.year)[day]
    except KeyError:
        raise SimPortfolioError(f"{day.isoformat()} is not an NYSE session.") from None


@lru_cache(maxsize=256)
def _positions(year: int) -> dict[date, int]:
    return {day: index for index, day in enumerate(sorted(sessions_in_year(year)))}


@lru_cache(maxsize=256)
def _sessions_before(year: int) -> int:
    return sum(len(sessions_in_year(value)) for value in range(_EPOCH_YEAR, year))
