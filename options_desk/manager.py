"""Risk decisions for the paper desk. Pure functions: state in, decision out."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class DeskLimits:
    """All fractions are of current paper equity unless the name says otherwise."""

    risk_per_trade: float = 0.01  # whole premium counts as risk; a 0DTE stop can be jumped
    max_open_risk: float = 0.02
    max_contracts: int = 10
    max_trades_per_day: int = 4
    max_consecutive_losses: int = 3
    daily_loss: float = 0.03
    max_drawdown: float = 0.15
    reentry_cooldown_minutes: float = 30.0
    skip_last_minutes: float = 45.0
    flat_before_expiry_minutes: float = 15.0
    max_spread_fraction: float = 0.10  # of the premium paid
    stop_loss: float = 0.25  # of the premium paid
    take_profit: float = 0.35
    lock_after_gain: float = 0.20
    lock_giveback: float = 0.50  # share of the best gain that may be returned

    def __post_init__(self) -> None:
        for name in (
            "risk_per_trade", "max_open_risk", "daily_loss", "max_drawdown", "max_spread_fraction",
            "stop_loss", "lock_after_gain", "lock_giveback",
        ):
            value = getattr(self, name)
            if not isinstance(value, float) or not 0 < value < 1:
                raise ValueError(f"{name} must be a float in (0, 1).")
        if self.take_profit <= 0 or self.risk_per_trade > self.max_open_risk:
            raise ValueError("take_profit must be positive and risk_per_trade within max_open_risk.")
        for name in ("max_contracts", "max_trades_per_day", "max_consecutive_losses"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ("reentry_cooldown_minutes", "skip_last_minutes", "flat_before_expiry_minutes"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be zero or more.")


@dataclass(frozen=True)
class DeskState:
    """What the desk knows when it is about to open a position."""

    equity: float
    day_start_equity: float
    peak_equity: float
    open_risk: float = 0.0
    open_directions: tuple[str, ...] = ()
    trades_today: int = 0
    consecutive_losses_today: int = 0
    minutes_since_exit: float | None = None
    minutes_to_close: float = math.inf
    halted: bool = False


def drawdown_breached(limits: DeskLimits, equity: float, peak: float) -> bool:
    return peak > 0 and (peak - equity) / peak >= limits.max_drawdown


def entry_block(limits: DeskLimits, state: DeskState, direction: str) -> str | None:
    """First reason a new position is not allowed, or None. Severest first."""

    if state.halted or drawdown_breached(limits, state.equity, state.peak_equity):
        return "drawdown halt; send /optionson to restart"
    if state.day_start_equity > 0 and (state.day_start_equity - state.equity) / state.day_start_equity >= limits.daily_loss:
        return "daily paper loss limit reached"
    if state.consecutive_losses_today >= limits.max_consecutive_losses:
        return "consecutive loss limit reached for today"
    if state.trades_today >= limits.max_trades_per_day:
        return "daily trade limit reached"
    if state.minutes_to_close < limits.skip_last_minutes:
        return "too close to the session close"
    if state.minutes_since_exit is not None and state.minutes_since_exit < limits.reentry_cooldown_minutes:
        return "cooling down after the last exit"
    if direction in state.open_directions:
        # SPY and SPX are the same bet; two of them is one position at double size.
        return "same-direction exposure is already open"
    return None


def size_contracts(
    limits: DeskLimits, equity: float, open_risk: float, max_loss_per_contract: float, *, scale: float = 1.0
) -> int:
    """Whole contracts whose total possible loss fits both risk budgets."""

    if max_loss_per_contract <= 0 or equity <= 0 or not 0 < scale <= 1:
        return 0
    budget = min(equity * limits.risk_per_trade * scale, equity * limits.max_open_risk - open_risk)
    return max(0, min(limits.max_contracts, math.floor(budget / max_loss_per_contract + 1e-9)))


def exit_reason(
    limits: DeskLimits, *, entry: float, bid: float, best_bid: float, minutes_to_expiry: float, reversed_signal: bool = False
) -> str | None:
    """Exit rule breached at the current bid, or None."""

    if minutes_to_expiry <= 0:
        return "expiry"
    gain = bid / entry - 1.0
    best = max(best_bid, bid) / entry - 1.0
    if gain <= -limits.stop_loss:
        return "stop"
    if gain >= limits.take_profit:
        return "target"
    if best >= limits.lock_after_gain and gain <= best * (1.0 - limits.lock_giveback):
        return "profit_lock"
    if minutes_to_expiry <= limits.flat_before_expiry_minutes:
        return "flat_before_expiry"
    if reversed_signal:
        return "signal_reversal"
    return None
