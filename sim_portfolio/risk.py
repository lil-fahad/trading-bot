"""Optional portfolio risk controls for the paper simulator.

Every control is off by default, so an unset policy reproduces the original
fills exactly. Prices are daily closes, which sets two honest limits:

- A stop is *observed* at a session close and *filled* at that symbol's next
  available close. A gap can therefore lose more than the configured stop.
- Volatility sizing reads closes up to the session before the fill, never the
  fill session itself.

Nothing here contacts a broker or submits an order.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

from .errors import SimPortfolioError

EXIT_HORIZON = "horizon"
EXIT_STOP = "stop_loss"
EXIT_TRAILING = "trailing_stop"
EXIT_DRAWDOWN = "drawdown_halt"

HALT_DRAWDOWN = "trading halted by the drawdown limit"
HALT_DAILY_LOSS = "trading paused by the daily loss limit"
REJECT_MAX_POSITIONS = "maximum number of open positions reached"
REJECT_NO_VOLATILITY = "not enough price history for volatility sizing"

_MIN_SIZE = Decimal("0.0001")


@dataclass(frozen=True)
class RiskPolicy:
    """Risk limits. Fractions are of price (stops) or of equity (halts).

    ``target_volatility`` is the annualized volatility each position is scaled
    towards. It only ever shrinks a position; it never adds leverage.
    ``drawdown_cooldown_sessions`` is how long entries stay blocked after a
    drawdown halt. ``None`` blocks them for the rest of the run.
    """

    stop_loss: Decimal | None = None
    trailing_stop: Decimal | None = None
    target_volatility: Decimal | None = None
    volatility_lookback: int = 20
    max_open_positions: int | None = None
    daily_loss_limit: Decimal | None = None
    max_drawdown: Decimal | None = None
    drawdown_cooldown_sessions: int | None = None

    def __post_init__(self) -> None:
        for field in ("stop_loss", "trailing_stop", "daily_loss_limit", "max_drawdown"):
            object.__setattr__(self, field, _fraction(getattr(self, field), field, upper=Decimal("1")))
        object.__setattr__(
            self,
            "target_volatility",
            _fraction(self.target_volatility, "target_volatility", upper=Decimal("5")),
        )
        _count(self.volatility_lookback, "volatility_lookback", low=5, high=252)
        if self.max_open_positions is not None:
            _count(self.max_open_positions, "max_open_positions", low=1, high=1000)
        if self.drawdown_cooldown_sessions is not None:
            _count(self.drawdown_cooldown_sessions, "drawdown_cooldown_sessions", low=1, high=2520)
            if self.max_drawdown is None:
                raise SimPortfolioError("drawdown_cooldown_sessions needs max_drawdown.")

    def to_dict(self) -> dict:
        return {
            "stop_loss": _text(self.stop_loss),
            "trailing_stop": _text(self.trailing_stop),
            "target_volatility": _text(self.target_volatility),
            "volatility_lookback": self.volatility_lookback,
            "max_open_positions": self.max_open_positions,
            "daily_loss_limit": _text(self.daily_loss_limit),
            "max_drawdown": _text(self.max_drawdown),
            "drawdown_cooldown_sessions": self.drawdown_cooldown_sessions,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "RiskPolicy":
        try:
            return cls(**payload)
        except TypeError:
            raise SimPortfolioError("Stored risk policy has unknown fields.") from None


def stop_reason(
    policy: RiskPolicy, side: str, entry_fill: Decimal, best_close: Decimal, close: Decimal
) -> str | None:
    """Return the stop breached at ``close``, or None. The fixed stop wins ties."""

    def adverse(reference: Decimal) -> Decimal:
        move = (reference - close) if side == "long" else (close - reference)
        return move / reference

    if policy.stop_loss is not None and adverse(entry_fill) >= policy.stop_loss:
        return EXIT_STOP
    if policy.trailing_stop is not None and adverse(best_close) >= policy.trailing_stop:
        return EXIT_TRAILING
    return None


def volatility_scale(policy: RiskPolicy, closes_before_fill: Sequence[Decimal], trading_days: int) -> Decimal | None:
    """Size multiplier in (0, 1]. None means there is not enough history to size.

    Refusing the trade is deliberate: sizing at full weight when the volatility
    is unknown would silently disable the control.
    """

    if policy.target_volatility is None:
        return Decimal("1")
    window = closes_before_fill[-(policy.volatility_lookback + 1):]
    if len(window) < policy.volatility_lookback + 1:
        return None
    returns = [float(current / previous) - 1.0 for previous, current in zip(window, window[1:])]
    realised = statistics.stdev(returns) * math.sqrt(trading_days)
    if realised <= 0:
        return Decimal("1")
    scale = Decimal(repr(float(policy.target_volatility) / realised))
    return max(_MIN_SIZE, min(Decimal("1"), scale))


class CircuitBreaker:
    """Tracks equity and decides whether new entries are allowed.

    ``observe`` is called once per session after the closing mark. Its verdict
    applies from the next session, because the loss is only known at the close.
    """

    def __init__(self, policy: RiskPolicy, starting_equity: Decimal) -> None:
        self._policy = policy
        self._peak = starting_equity
        self._previous = starting_equity
        self._halt_left: int | None = 0  # None means halted for the rest of the run
        self._daily_block = False
        self.drawdown_halts: list[date] = []
        self.daily_loss_halts: list[date] = []

    @property
    def block_reason(self) -> str | None:
        if self._halt_left is None or self._halt_left > 0:
            return HALT_DRAWDOWN
        if self._daily_block:
            return HALT_DAILY_LOSS
        return None

    def observe(self, day: date, equity: Decimal) -> bool:
        """Record a closing equity. True means liquidate: the drawdown limit just broke."""

        policy = self._policy
        self._daily_block = False
        if policy.daily_loss_limit is not None and self._previous > 0:
            if (self._previous - equity) / self._previous >= policy.daily_loss_limit:
                self._daily_block = True
                self.daily_loss_halts.append(day)
        self._previous = equity

        if self._halt_left is None:
            return False
        if self._halt_left > 0:
            self._halt_left -= 1
            if self._halt_left == 0:
                # Measure the next drawdown from here; the old peak would re-trip at once.
                self._peak = equity
            return False
        self._peak = max(self._peak, equity)
        if policy.max_drawdown is None or self._peak <= 0:
            return False
        if (self._peak - equity) / self._peak < policy.max_drawdown:
            return False
        self._halt_left = policy.drawdown_cooldown_sessions
        self.drawdown_halts.append(day)
        return True


def _fraction(value: object, field: str, *, upper: Decimal) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, (float, bool)):
        raise SimPortfolioError(f"{field} must be a decimal string or integer, not a binary float.")
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception:
        raise SimPortfolioError(f"{field} is not a finite decimal.") from None
    if not number.is_finite() or not Decimal("0") < number < upper:
        raise SimPortfolioError(f"{field} must be above 0 and below {upper}.")
    return number


def _count(value: object, field: str, *, low: int, high: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise SimPortfolioError(f"{field} must be an integer from {low} to {high}.")


def _text(value: Decimal | None) -> str | None:
    return None if value is None else format(value, "f")
