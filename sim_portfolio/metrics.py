"""Performance statistics for a simulated equity curve. Pure functions, no I/O."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from decimal import Decimal

from .errors import SimPortfolioError


def total_return(starting_cash: Decimal, ending_equity: Decimal) -> Decimal:
    if starting_cash <= 0:
        raise SimPortfolioError("starting cash must be positive.")
    return (ending_equity / starting_cash) - Decimal("1")


def max_drawdown(equities: list[Decimal]) -> Decimal:
    """Largest peak-to-trough decline as a positive fraction of the peak."""

    if not equities:
        return Decimal("0")
    peak = equities[0]
    worst = Decimal("0")
    for equity in equities:
        if equity > peak:
            peak = equity
        if peak > 0:
            decline = (peak - equity) / peak
            if decline > worst:
                worst = decline
    return worst


def sharpe_ratio(equities: list[Decimal], trading_days: int = 252) -> float | None:
    """Annualized Sharpe of session simple returns. Risk-free rate is zero.

    ``trading_days`` defaults to 252, the NYSE year used for annualization.

    Uses the sample standard deviation. Undefined when fewer than two returns
    exist, equity is non-positive, or volatility is zero.
    """

    if trading_days <= 0:
        raise SimPortfolioError("trading_days must be positive.")
    if len(equities) < 3:
        return None
    returns: list[float] = []
    for previous, current in zip(equities, equities[1:]):
        if previous <= 0 or not current.is_finite():
            return None
        returns.append(float(current / previous - Decimal("1")))
    if len(returns) < 2:
        return None
    deviation = statistics.stdev(returns)
    if deviation == 0 or not math.isfinite(deviation):
        return None
    value = statistics.fmean(returns) / deviation * math.sqrt(trading_days)
    if not math.isfinite(value):
        return None
    return value


def win_rate(pnls: list[Decimal]) -> Decimal | None:
    """Share of closed trades with strictly positive net P/L. Costs are included."""

    if not pnls:
        return None
    wins = sum(1 for pnl in pnls if pnl > 0)
    return Decimal(wins) / Decimal(len(pnls))


def hit_rate_by_horizon(scored: list[tuple[int, bool | None]]) -> dict[int, dict[str, object]]:
    """Directional hit rate of scored long/short signals, grouped by horizon.

    ``None`` hits are pending and stay out of the rate. Flat signals are not
    passed in. A hit is a long whose forecast-window close rose, or a short
    whose forecast-window close fell. A zero return is not a hit.
    """

    buckets: dict[int, list[bool | None]] = defaultdict(list)
    for horizon, hit in scored:
        buckets[horizon].append(hit)
    report: dict[int, dict[str, object]] = {}
    for horizon, hits in buckets.items():
        known = [hit for hit in hits if hit is not None]
        hit_count = sum(1 for hit in known if hit)
        rate = None if not known else Decimal(hit_count) / Decimal(len(known))
        report[horizon] = {
            "scored": len(known),
            "hits": hit_count,
            "pending": len(hits) - len(known),
            "hit_rate": rate,
        }
    return report
