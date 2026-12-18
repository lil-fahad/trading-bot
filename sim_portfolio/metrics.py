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
    """Annualized Sharpe of session simple returns. Risk-free rate is zero."""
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
    return value if math.isfinite(value) else None


def win_rate(pnls: list[Decimal]) -> Decimal | None:
    """Share of closed trades with strictly positive net P/L. Costs are included."""
    if not pnls:
        return None
    wins = sum(1 for pnl in pnls if pnl > 0)
    return Decimal(wins) / Decimal(len(pnls))


def profit_factor(pnls: list[Decimal]) -> Decimal | None:
    """Gross winning P/L divided by absolute gross losing P/L.

    Returns None when there are no closed trades or no losing trades; an
    all-losing sample returns zero. P/L values must already include costs.
    """
    if not pnls:
        return None
    gross_profit = sum((pnl for pnl in pnls if pnl > 0), Decimal("0"))
    gross_loss = -sum((pnl for pnl in pnls if pnl < 0), Decimal("0"))
    if gross_loss == 0:
        return None
    return gross_profit / gross_loss


def expectancy(pnls: list[Decimal]) -> Decimal | None:
    """Average net P/L per closed trade, in the portfolio currency."""
    if not pnls:
        return None
    return sum(pnls, Decimal("0")) / Decimal(len(pnls))


def hit_rate_by_horizon(scored: list[tuple[int, bool | None]]) -> dict[int, dict[str, object]]:
    """Directional hit rate grouped by horizon; pending signals stay out of the rate."""
    buckets: dict[int, list[bool | None]] = defaultdict(list)
    for horizon, hit in scored:
        buckets[horizon].append(hit)
    report: dict[int, dict[str, object]] = {}
    for horizon, hits in buckets.items():
        known = [hit for hit in hits if hit is not None]
        hit_count = sum(1 for hit in known if hit)
        rate = None if not known else Decimal(hit_count) / Decimal(len(known))
        report[horizon] = {"scored": len(known), "hits": hit_count, "pending": len(hits) - len(known), "hit_rate": rate}
    return report
