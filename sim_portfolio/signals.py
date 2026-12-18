"""Signal input for any forecaster.

A caller can pass ``ForecastSignal`` values from a model, a CSV file, or a
``Forecaster`` implementation. This module does not import or run a model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Mapping, Protocol, Sequence

from .errors import SimPortfolioError
from .market import normalize_symbol, require_nyse_session

if TYPE_CHECKING:
    from .prices import PriceBar

_SOURCE = re.compile(r"[A-Za-z0-9_.:-]{1,80}")
_SIGNAL_ID = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
_DIRECTIONS = {"long", "short", "flat"}
_DIRECTION_ALIASES = {
    "long": "long",
    "buy": "long",
    "up": "long",
    "short": "short",
    "sell": "short",
    "down": "short",
    "flat": "flat",
    "hold": "flat",
    "abstain": "flat",
    "neutral": "flat",
}


def _decimal(value: object, field: str) -> Decimal:
    if isinstance(value, float) or isinstance(value, bool):
        raise SimPortfolioError(f"{field} must be a decimal string or integer, not a binary float.")
    try:
        number = Decimal(value if isinstance(value, str) else str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise SimPortfolioError(f"{field} is not a finite decimal.") from None
    if not number.is_finite():
        raise SimPortfolioError(f"{field} is not a finite decimal.")
    return number


def _date(value: object) -> date:
    if isinstance(value, datetime):
        raise SimPortfolioError("Signal dates must be NYSE session dates, not timestamps.")
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            raise SimPortfolioError("Signal as_of must be an ISO date.") from None
    raise SimPortfolioError("Signal as_of must be an ISO date.")


@dataclass(frozen=True)
class ForecastSignal:
    """One directional forecast known at the close of ``as_of``.

    ``horizon`` is the number of NYSE sessions held after the configured entry
    close, not calendar days. With ``next_close`` this means entry on the next
    session and exit ``horizon`` sessions after that entry. ``as_of`` is the
    signal's session date in America/New_York.
    ``direction`` is ``long``, ``short``, or ``flat``. ``flat`` is recorded
    and is not a trade.
    """

    symbol: str
    as_of: date
    horizon: int
    direction: str
    source: str = "external"
    confidence: Decimal | None = None
    target_return: Decimal | None = None
    signal_id: str | None = None

    def __post_init__(self) -> None:
        symbol = normalize_symbol(self.symbol)
        as_of = require_nyse_session(_date(self.as_of), what="Signal as_of")
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int) or not 1 <= self.horizon <= 252:
            raise SimPortfolioError("horizon must be an integer from 1 to 252 sessions.")
        direction = _DIRECTION_ALIASES.get(str(self.direction).strip().lower())
        if direction not in _DIRECTIONS:
            raise SimPortfolioError("direction must be long, short, or flat.")
        source = str(self.source).strip()
        if not _SOURCE.fullmatch(source):
            raise SimPortfolioError("signal source must be 1–80 letters, digits, or ._:-")
        confidence = None if self.confidence is None else _decimal(self.confidence, "confidence")
        if confidence is not None and not Decimal("0") <= confidence <= Decimal("1"):
            raise SimPortfolioError("confidence must be between 0 and 1.")
        target = None if self.target_return is None else _decimal(self.target_return, "target_return")
        signal_id = None if self.signal_id is None else str(self.signal_id).strip()
        if signal_id is not None and not _SIGNAL_ID.fullmatch(signal_id):
            raise SimPortfolioError("signal_id must be 1–64 letters, digits, or ._:-")
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "as_of", as_of)
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "target_return", target)
        object.__setattr__(self, "signal_id", signal_id)


class Forecaster(Protocol):
    """Produce a signal for the last bar of ``history`` only.

    Implementations must use ``history`` and must not read later prices.
    ``replay`` calls this once per prefix, so a signal cannot see future rows
    through this interface. Return ``None`` when there is no signal.
    """

    def forecast(self, symbol: str, history: Sequence[PriceBar]) -> ForecastSignal | None:
        ...


def signal_from_mapping(row: Mapping[str, object]) -> ForecastSignal:
    """Build a signal from a dict or CSV row.

    Accepts ``direction`` or ``signal`` (``up``/``down``/``abstain`` as well as
    ``long``/``short``/``flat``). Unknown models can emit this shape without
    this package importing them.
    """

    direction = row.get("direction", row.get("signal", "flat"))
    as_of = row.get("as_of", row.get("date"))
    horizon = row.get("horizon", row.get("horizon_sessions"))
    if horizon is None:
        raise SimPortfolioError("A signal needs horizon.")
    try:
        horizon_int = int(str(horizon))
    except (TypeError, ValueError):
        raise SimPortfolioError("horizon must be an integer from 1 to 252 sessions.") from None
    confidence = row.get("confidence")
    target = row.get("target_return")
    signal_id = row.get("signal_id") or row.get("id")
    return ForecastSignal(
        symbol=str(row.get("symbol", "")),
        as_of=as_of,  # type: ignore[arg-type]
        horizon=horizon_int,
        direction=str(direction),
        source=str(row.get("source") or "external"),
        confidence=None if confidence in (None, "") else confidence,  # type: ignore[arg-type]
        target_return=None if target in (None, "") else target,  # type: ignore[arg-type]
        signal_id=None if signal_id in (None, "") else str(signal_id),
    )


def signals_from_forecaster(forecaster: Forecaster, bars: Sequence[PriceBar]) -> list[ForecastSignal]:
    """Walk each symbol one bar at a time and keep signals for that bar only."""

    grouped: dict[str, list[PriceBar]] = {}
    for bar in bars:
        grouped.setdefault(bar.symbol, []).append(bar)
    emitted: list[ForecastSignal] = []
    for symbol, series in grouped.items():
        ordered = tuple(sorted(series, key=lambda bar: bar.date))
        for index in range(len(ordered)):
            history = ordered[: index + 1]
            signal = forecaster.forecast(symbol, history)
            if signal is None:
                continue
            if signal.symbol != symbol or signal.as_of != history[-1].date:
                raise SimPortfolioError(
                    "Forecaster returned a signal that is not for the latest supplied bar."
                )
            emitted.append(signal)
    return emitted
