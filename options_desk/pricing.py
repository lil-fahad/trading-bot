"""European option values, Greeks, and a pessimistic fill model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

_NORMAL = NormalDist()


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    theta_per_day: float
    vega_per_point: float


def black_scholes(
    kind: str, spot: float, strike: float, years: float, volatility: float, rate: float = 0.04, dividend: float = 0.013
) -> Greeks:
    """Price one option. At or after expiry this is the intrinsic value."""

    if kind not in {"call", "put"}:
        raise ValueError("kind must be call or put.")
    if not all(math.isfinite(value) for value in (spot, strike, years, volatility)) or min(spot, strike, volatility) <= 0:
        raise ValueError("spot, strike, and volatility must be positive and finite.")
    sign = 1.0 if kind == "call" else -1.0
    if years <= 0:
        value = max(sign * (spot - strike), 0.0)
        return Greeks(value, sign if value > 0 else 0.0, 0.0, 0.0, 0.0)
    root = math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate - dividend + volatility**2 / 2) * years) / (volatility * root)
    d2 = d1 - volatility * root
    grow, discount = math.exp(-dividend * years), math.exp(-rate * years)
    density = _NORMAL.pdf(d1)
    price = sign * (spot * grow * _NORMAL.cdf(sign * d1) - strike * discount * _NORMAL.cdf(sign * d2))
    theta = (
        -spot * grow * density * volatility / (2 * root)
        - sign * rate * strike * discount * _NORMAL.cdf(sign * d2)
        + sign * dividend * spot * grow * _NORMAL.cdf(sign * d1)
    )
    return Greeks(
        price=max(price, 0.0),
        delta=sign * grow * _NORMAL.cdf(sign * d1),
        gamma=grow * density / (spot * volatility * root),
        theta_per_day=theta / 365.0,
        vega_per_point=spot * grow * density * root / 100.0,
    )


def strike_for_delta(
    kind: str, spot: float, delta: float, years: float, volatility: float,
    *, step: float = 1.0, rate: float = 0.04, dividend: float = 0.013,
) -> float:
    """Listed strike closest to an absolute delta."""

    if not 0 < delta < 1 or years <= 0 or step <= 0:
        raise ValueError("delta must be in (0, 1); years and step must be positive.")
    probability = min(delta * math.exp(dividend * years), 0.999)
    d1 = _NORMAL.inv_cdf(probability) * (1.0 if kind == "call" else -1.0)
    strike = spot * math.exp(-d1 * volatility * math.sqrt(years) + (rate - dividend + volatility**2 / 2) * years)
    return max(step, round(strike / step) * step)


@dataclass(frozen=True)
class ExecutionModel:
    """Buy at the ask, sell at the bid, and pay a fee on every contract.

    The spread is an assumption, not a quote. It is deliberately wider than a
    liquid index option usually trades, because a paper result that only works
    at the midpoint is not a result.
    """

    min_half_spread: float = 0.02
    half_spread_fraction: float = 0.01
    fee_per_contract: float = 0.65

    def half_spread(self, mid: float) -> float:
        return max(self.min_half_spread, self.half_spread_fraction * mid)

    def buy(self, mid: float) -> float:
        return mid + self.half_spread(mid)

    def sell(self, mid: float) -> float:
        return max(mid - self.half_spread(mid), 0.0)

    def spread_fraction(self, mid: float) -> float:
        """Round-trip spread as a share of the price paid."""

        ask = self.buy(mid)
        return (ask - self.sell(mid)) / ask
