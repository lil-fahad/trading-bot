"""Daily options backtest on an index close and its implied-volatility index.

Option prices are modelled, not historical quotes: Black-Scholes at the VIX
level, with one volatility for every strike. Signals use closes up to a
session; the trade fills at the next close, at the bid or ask, with fees.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import date
from typing import Callable, Sequence

from .manager import DeskLimits, size_contracts
from .pricing import ExecutionModel, black_scholes, strike_for_delta

MULTIPLIER = 100
RATE, DIVIDEND = 0.025, 0.02
SESSIONS = 252
Signal = Callable[[Sequence[float]], int]


def trend_signal(closes: Sequence[float]) -> int:
    """Majority direction across 3, 6, and 12 months."""

    if len(closes) < 253:
        return 0
    votes = sum(1 if closes[-1] > closes[-1 - span] else -1 for span in (63, 126, 252))
    return 1 if votes > 0 else -1


def momentum_signal(closes: Sequence[float]) -> int:
    """Daily version of the live bot's rule: EMA(5) against EMA(13) plus a recent move."""

    if len(closes) < 20:
        return 0
    fast, slow = _ema(closes[-14:], 5), _ema(closes[-20:], 13)
    change = closes[-1] / closes[-7] - 1.0
    if fast > slow and change > 0.01:
        return 1
    if fast < slow and change < -0.01:
        return -1
    return 0


def breakout_signal(closes: Sequence[float]) -> int:
    """New 20-session closing high or low."""

    if len(closes) < 21:
        return 0
    window = closes[-21:-1]
    return 1 if closes[-1] > max(window) else -1 if closes[-1] < min(window) else 0


def pullback_signal(closes: Sequence[float]) -> int:
    """Two-day exhaustion against the 200-session trend."""

    if len(closes) < 200:
        return 0
    moves = (closes[-2] - closes[-3], closes[-1] - closes[-2])
    gain, loss = sum(max(m, 0.0) for m in moves), sum(max(-m, 0.0) for m in moves)
    if gain + loss == 0:
        return 0
    rsi = 100.0 * gain / (gain + loss)
    above = closes[-1] > statistics.fmean(closes[-200:])
    return 1 if above and rsi < 10 else -1 if not above and rsi > 90 else 0


@dataclass(frozen=True)
class Structure:
    """``buy`` and ``sell`` are absolute deltas; None leaves that leg out."""

    name: str
    buy: float | None
    sell: float | None
    credit: bool = False
    take_profit: float = 1.0  # of debit paid, or of credit received
    stop_loss: float = 0.5


SIGNALS: dict[str, Signal] = {
    "trend": trend_signal, "momentum": momentum_signal, "breakout": breakout_signal, "pullback": pullback_signal,
}
STRUCTURES = (
    Structure("long_option", buy=0.50, sell=None),
    Structure("debit_spread", buy=0.50, sell=0.25),
    Structure("credit_spread", buy=0.15, sell=0.30, credit=True, take_profit=0.5, stop_loss=2.0),
)


@dataclass
class _Position:
    direction: int
    legs: tuple[tuple[int, str, float], ...]  # (+1 long / -1 short, kind, strike)
    contracts: int
    entry: float  # debit paid per share; negative for a credit
    expiry: int
    opened: int


@dataclass(frozen=True)
class Trade:
    opened: date
    closed: date
    direction: int
    contracts: int
    pnl: float
    reason: str


def run(
    days: Sequence[date], closes: Sequence[float], implied: Sequence[float], signal: Signal, structure: Structure, *,
    limits: DeskLimits = DeskLimits(risk_per_trade=0.02, max_open_risk=0.02, max_contracts=100_000),
    execution: ExecutionModel = ExecutionModel(), starting_cash: float = 100_000.0,
    tenor: int = 21, exit_with: int = 5,
) -> tuple[list[float], list[Trade]]:
    """Return the equity curve (at liquidation value) and closed trades."""

    if not len(days) == len(closes) == len(implied):
        raise ValueError("days, closes, and implied volatility must have the same length.")
    if not 0 < exit_with < tenor:
        raise ValueError("exit_with must be between zero and tenor.")
    cash, position = starting_cash, None
    pending_entry, pending_exit = 0, None
    equity, trades = [], []

    def value(pos: _Position, index: int, *, opening: bool = False) -> float:
        """Cash needed to open (+), or received on closing, per share."""

        years = (pos.expiry - index) / SESSIONS
        total = 0.0
        for side, kind, strike in pos.legs:
            mid = black_scholes(kind, closes[index], strike, years, implied[index], RATE, DIVIDEND).price
            buying = (side > 0) == opening
            total += side * (execution.buy(mid) if buying else execution.sell(mid))
        return total

    def fees(pos: _Position) -> float:
        return len(pos.legs) * pos.contracts * execution.fee_per_contract

    for index in range(len(days)):
        if position and pending_exit:
            proceeds = value(position, index)
            cash += proceeds * position.contracts * MULTIPLIER - fees(position)
            pnl = (proceeds - position.entry) * position.contracts * MULTIPLIER - 2 * fees(position)
            trades.append(Trade(days[position.opened], days[index], position.direction, position.contracts, pnl, pending_exit))
            position, pending_exit = None, None
        elif position is None and pending_entry and index + tenor < len(days):
            opened = _build(structure, pending_entry, closes[index], implied[index], index, tenor)
            if opened:
                opened.entry = value(opened, index, opening=True)
                width = abs(opened.legs[0][2] - opened.legs[-1][2])
                worst = width + opened.entry if structure.credit else opened.entry
                usable = opened.entry < 0 < worst if structure.credit else worst > 0
                fee = 2 * len(opened.legs) * execution.fee_per_contract
                contracts = size_contracts(limits, cash, 0.0, worst * MULTIPLIER + fee) if usable else 0
                if contracts:
                    opened.contracts = contracts
                    cash -= opened.entry * contracts * MULTIPLIER + fees(opened)
                    position = opened
        pending_entry = 0

        liquidation = value(position, index) if position else 0.0
        equity.append(cash + (liquidation * position.contracts * MULTIPLIER if position else 0.0))
        view = signal(closes[max(0, index - 252):index + 1])
        if position is None:
            pending_entry = view
        else:
            gain = (liquidation - position.entry) / abs(position.entry)
            if gain <= -structure.stop_loss:
                pending_exit = "stop"
            elif gain >= structure.take_profit:
                pending_exit = "target"
            elif position.expiry - index <= exit_with + 1:
                pending_exit = "time"
            elif view == -position.direction:
                pending_exit = "signal_reversal"
    return equity, trades


def _build(structure: Structure, direction: int, spot: float, sigma: float, index: int, tenor: int) -> _Position | None:
    # A bullish debit uses calls; a bullish credit sells puts.
    kind = "call" if (direction > 0) != structure.credit else "put"
    step = 1.0 if spot >= 100 else 0.5
    legs = []
    for side, delta in ((1, structure.buy), (-1, structure.sell)):
        if delta is not None:
            strike = strike_for_delta(kind, spot, delta, tenor / SESSIONS, sigma, step=step, rate=RATE, dividend=DIVIDEND)
            legs.append((side, kind, strike))
    if len({strike for _, _, strike in legs}) != len(legs):
        return None
    return _Position(direction, tuple(legs), 0, 0.0, index + tenor, index)


def _ema(values: Sequence[float], span: int) -> float:
    alpha, result = 2.0 / (span + 1), values[0]
    for value in values[1:]:
        result = alpha * value + (1 - alpha) * result
    return result
