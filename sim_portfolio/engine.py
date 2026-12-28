"""Simulate fills, position sizing, and daily marks from signals and prices.

Fill rules
----------
``next_close`` (default): the signal is known at the close of ``as_of``, so the
entry fill is the next session's close. The position is held for ``horizon``
sessions after entry and exits at that close.

``signal_close``: enter at the ``as_of`` close and exit ``horizon`` sessions
later. This uses the same close that formed the signal, so it is optimistic
and exists only for comparison.

Signal direction accuracy uses the same entry and exit closes as the trade:
for ``next_close``, entry is the next session close and exit is ``horizon``
sessions after entry; for ``signal_close``, entry is the ``as_of`` close and
exit is ``horizon`` sessions later. Direction accuracy is before costs; trade
P/L uses adverse fill prices, fees, slippage, and applicable dividends.

An optional ``RiskPolicy`` adds stops, volatility sizing, and circuit breakers.
A stop seen at one close fills at the symbol's next close under either fill
rule, so the engine never trades on a price it has not yet observed.

Dates are NYSE session dates in America/New_York. No function in this module
reads the network or submits an order.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP, ROUND_UP

from .errors import SimPortfolioError
from .market import CURRENCY, EXCHANGE, TIMEZONE, TRADING_DAYS
from .prices import PriceBar
from .risk import (
    EXIT_DRAWDOWN,
    EXIT_HORIZON,
    REJECT_MAX_POSITIONS,
    REJECT_NO_VOLATILITY,
    CircuitBreaker,
    RiskPolicy,
    stop_reason,
    volatility_scale,
)
from .signals import ForecastSignal

FILL_NEXT_CLOSE = "next_close"
FILL_SIGNAL_CLOSE = "signal_close"
SIZING_FRACTION = "fraction_of_equity"
SIZING_FIXED = "fixed_notional"

CENT = Decimal("0.01")
SHARE = Decimal("0.0001")
BPS = Decimal("10000")


def money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def shares_down(value: Decimal) -> Decimal:
    return value.quantize(SHARE, rounding=ROUND_DOWN)


@dataclass(frozen=True)
class SimConfig:
    """Costs, fill timing, and position sizing for one virtual US equity portfolio.

    Cash is USD. ``trading_days`` annualizes Sharpe with the NYSE convention of
    252 sessions. The exchange is NYSE and the timezone is America/New_York.
    """

    starting_cash: Decimal = Decimal("100000.00")
    fill_rule: str = FILL_NEXT_CLOSE
    fee_bps: Decimal = Decimal("1")
    slippage_bps: Decimal = Decimal("5")
    sizing: str = SIZING_FRACTION
    fraction: Decimal = Decimal("0.10")
    fixed_notional: Decimal | None = None
    max_gross_fraction: Decimal = Decimal("1")
    trading_days: int = TRADING_DAYS
    exchange: str = EXCHANGE
    timezone: str = TIMEZONE
    currency: str = CURRENCY
    allow_short: bool = False
    risk: RiskPolicy | None = None

    def __post_init__(self) -> None:
        starting = _positive_money(self.starting_cash, "starting_cash")
        if self.fill_rule not in {FILL_NEXT_CLOSE, FILL_SIGNAL_CLOSE}:
            raise SimPortfolioError("fill_rule must be next_close or signal_close.")
        fee = _bps(self.fee_bps, "fee_bps")
        slippage = _bps(self.slippage_bps, "slippage_bps")
        if self.sizing not in {SIZING_FRACTION, SIZING_FIXED}:
            raise SimPortfolioError("sizing must be fraction_of_equity or fixed_notional.")
        fraction = _unit_fraction(self.fraction, "fraction")
        fixed = None if self.fixed_notional is None else _positive_money(self.fixed_notional, "fixed_notional")
        gross_cap = _unit_fraction(self.max_gross_fraction, "max_gross_fraction")
        if gross_cap > Decimal("5"):
            raise SimPortfolioError("max_gross_fraction cannot exceed 5.")
        if self.sizing == SIZING_FRACTION and fraction > gross_cap:
            raise SimPortfolioError("fraction cannot exceed max_gross_fraction.")
        if self.sizing == SIZING_FIXED and fixed is None:
            raise SimPortfolioError("fixed_notional sizing needs fixed_notional.")
        if not isinstance(self.allow_short, bool):
            raise SimPortfolioError("allow_short must be a boolean.")
        if self.risk is not None and not isinstance(self.risk, RiskPolicy):
            raise SimPortfolioError("risk must be a RiskPolicy.")
        if isinstance(self.trading_days, bool) or not isinstance(self.trading_days, int) or not 1 <= self.trading_days <= 366:
            raise SimPortfolioError("trading_days must be an integer from 1 to 366.")
        exchange = str(self.exchange).strip().upper()
        if exchange != EXCHANGE:
            raise SimPortfolioError("exchange must be NYSE.")
        timezone = str(self.timezone).strip()
        if timezone != TIMEZONE:
            raise SimPortfolioError("timezone must be America/New_York.")
        currency = str(self.currency).strip().upper()
        if currency != CURRENCY:
            raise SimPortfolioError("currency must be USD.")
        object.__setattr__(self, "starting_cash", starting)
        object.__setattr__(self, "exchange", exchange)
        object.__setattr__(self, "timezone", timezone)
        object.__setattr__(self, "currency", currency)
        object.__setattr__(self, "fee_bps", fee)
        object.__setattr__(self, "slippage_bps", slippage)
        object.__setattr__(self, "fraction", fraction)
        object.__setattr__(self, "fixed_notional", fixed)
        object.__setattr__(self, "max_gross_fraction", gross_cap)


def _as_decimal(value: object, field: str) -> Decimal:
    if isinstance(value, float) or isinstance(value, bool):
        raise SimPortfolioError(f"{field} must be a decimal string or integer, not a binary float.")
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception:
        raise SimPortfolioError(f"{field} is not a finite decimal.") from None
    if not number.is_finite():
        raise SimPortfolioError(f"{field} is not a finite decimal.")
    return number


def _positive_money(value: object, field: str) -> Decimal:
    number = money(_as_decimal(value, field))
    if number <= 0:
        raise SimPortfolioError(f"{field} must be positive.")
    return number


def _bps(value: object, field: str) -> Decimal:
    number = _as_decimal(value, field)
    if number < 0 or number >= BPS:
        raise SimPortfolioError(f"{field} must be from 0 up to, but not including, 10000.")
    return number


def _unit_fraction(value: object, field: str) -> Decimal:
    number = _as_decimal(value, field)
    if number <= 0:
        raise SimPortfolioError(f"{field} must be positive.")
    return number


@dataclass(frozen=True)
class LotResult:
    signal_id: str
    symbol: str
    side: str
    qty: Decimal
    entry_date: date
    entry_close: Decimal
    entry_fill: Decimal
    entry_fee: Decimal
    exit_date: date | None
    exit_close: Decimal | None
    exit_fill: Decimal | None
    exit_fee: Decimal | None
    pnl: Decimal | None
    status: str
    exit_reason: str | None = None


@dataclass(frozen=True)
class MarkRow:
    session_date: date
    equity: Decimal
    cash: Decimal
    gross: Decimal
    benchmark_equity: Decimal | None


@dataclass(frozen=True)
class SignalScore:
    signal_id: str
    status: str
    hit: bool | None
    actual_return: Decimal | None
    reject_reason: str | None


@dataclass(frozen=True)
class SimResult:
    cash: Decimal
    lots: tuple[LotResult, ...]
    marks: tuple[MarkRow, ...]
    scores: tuple[SignalScore, ...]


@dataclass
class _Plan:
    signal: ForecastSignal
    entry_index: int | None
    exit_index: int | None
    hit: bool | None
    actual_return: Decimal | None


@dataclass
class _OpenLot:
    signal_id: str
    symbol: str
    side: str
    qty: Decimal
    entry_date: date
    entry_close: Decimal
    entry_fill: Decimal
    entry_fee: Decimal
    exit_index: int | None
    dividend_cash: Decimal = Decimal("0")
    best_close: Decimal = Decimal("0")
    pending_exit: str | None = None


def slipped_price(close: Decimal, side: str, *, entry: bool, slippage_bps: Decimal) -> Decimal:
    """Adverse fill: buys pay more, sells receive less."""

    slip = slippage_bps / BPS
    pays_up = (side == "long" and entry) or (side == "short" and not entry)
    factor = Decimal("1") + slip if pays_up else Decimal("1") - slip
    if factor <= 0:
        raise SimPortfolioError("Slippage is too large for a positive fill price.")
    return close * factor


def _fit_long(shares: Decimal, fill: Decimal, fee_rate: Decimal, cash: Decimal) -> tuple[Decimal, Decimal, Decimal]:
    while shares > 0:
        notional = money(shares * fill)
        fee = money(notional * fee_rate)
        if notional + fee <= cash:
            return shares, notional, fee
        deficit = notional + fee - cash
        step = (deficit / fill).quantize(SHARE, rounding=ROUND_UP)
        if step < SHARE:
            step = SHARE
        shares -= step
    return Decimal("0"), Decimal("0"), Decimal("0")


def _series_maps(bars: list[PriceBar]) -> dict[str, list[PriceBar]]:
    grouped: dict[str, list[PriceBar]] = {}
    for bar in bars:
        grouped.setdefault(bar.symbol, []).append(bar)
    for symbol, series in grouped.items():
        ordered = sorted(series, key=lambda bar: bar.date)
        dates = [bar.date for bar in ordered]
        if len(dates) != len(set(dates)):
            raise SimPortfolioError(f"Duplicate price dates for {symbol}.")
        grouped[symbol] = ordered
    return grouped


def _ffill_factory(series: list[PriceBar]):
    dates = [bar.date for bar in series]
    closes = [bar.close for bar in series]

    def at(day: date) -> Decimal | None:
        index = bisect_right(dates, day) - 1
        if index < 0:
            return None
        return closes[index]

    return at


def simulate(config: SimConfig, bars: list[PriceBar], signals: list[ForecastSignal]) -> SimResult:
    """Replay ``signals`` against ``bars`` from an empty book. Pure function."""

    if not isinstance(config, SimConfig):
        raise SimPortfolioError("config must be a SimConfig.")
    for signal in signals:
        if not signal.signal_id:
            raise SimPortfolioError("Each signal needs a signal_id before simulation.")
    ids = [signal.signal_id for signal in signals]
    if len(ids) != len(set(ids)):
        raise SimPortfolioError("Duplicate signal_id in one simulation.")

    grouped = _series_maps(list(bars))
    index_of: dict[str, dict[date, int]] = {
        symbol: {bar.date: index for index, bar in enumerate(series)} for symbol, series in grouped.items()
    }
    # Same-day signals fill in symbol order. The stored id includes the portfolio
    # name, so sorting on that id would change the paper result.
    ordered_signals = sorted(signals, key=lambda signal: (signal.as_of, signal.symbol, signal.signal_id or ""))
    plans: list[_Plan] = []
    scores: dict[str, SignalScore] = {}

    for signal in ordered_signals:
        series = grouped.get(signal.symbol)
        lookup = index_of.get(signal.symbol, {})
        if series is None or signal.as_of not in lookup:
            scores[signal.signal_id] = SignalScore(signal.signal_id, "recorded", None, None, None)
            continue
        origin = lookup[signal.as_of]
        entry_index = origin + 1 if config.fill_rule == FILL_NEXT_CLOSE else origin
        exit_index = entry_index + signal.horizon
        hit: bool | None = None
        actual: Decimal | None = None
        if entry_index < len(series) and exit_index < len(series):
            start_close = series[entry_index].close
            end_close = series[exit_index].close
            actual = (end_close / start_close) - Decimal("1")
            if signal.direction == "long":
                hit = actual > 0
            elif signal.direction == "short":
                hit = actual < 0
        if signal.direction == "flat":
            scores[signal.signal_id] = SignalScore(signal.signal_id, "flat", None, actual, None)
            continue
        plans.append(
            _Plan(
                signal=signal,
                entry_index=entry_index if entry_index < len(series) else None,
                exit_index=exit_index if exit_index < len(series) else None,
                hit=hit,
                actual_return=actual,
            )
        )
        scores[signal.signal_id] = SignalScore(signal.signal_id, "recorded", hit, actual, None)

    symbols = sorted({signal.symbol for signal in ordered_signals if signal.symbol in grouped})
    dates = sorted({bar.date for symbol in symbols for bar in grouped[symbol]})
    if not dates:
        return SimResult(config.starting_cash, (), (), tuple(scores[signal.signal_id] for signal in ordered_signals if signal.signal_id in scores))

    entries_on: dict[date, list[_Plan]] = {}
    for plan in plans:
        if plan.entry_index is None:
            continue
        entry_date = grouped[plan.signal.symbol][plan.entry_index].date
        entries_on.setdefault(entry_date, []).append(plan)

    ffill = {symbol: _ffill_factory(grouped[symbol]) for symbol in symbols}
    benchmark_shares, benchmark_cash = _benchmark_holdings(config, symbols, grouped, ffill, dates[0])

    cash = config.starting_cash
    open_lots: list[_OpenLot] = []
    closed: list[LotResult] = []
    marks: list[MarkRow] = []
    fee_rate = config.fee_bps / BPS
    policy = config.risk
    breaker = None if policy is None else CircuitBreaker(policy, config.starting_cash)

    for day in dates:
        # Apply ex-date dividends to positions held before today's close. The
        # split-adjusted close remains the execution and marking price.
        for symbol in symbols:
            bar_index = index_of[symbol].get(day)
            if bar_index is None:
                continue
            action_bar = grouped[symbol][bar_index]
            # The simulator contract uses split-adjusted closes. Yahoo Finance
            # already restates historical Close and per-share dividends for splits;
            # applying this metadata ratio to quantity again would double-count it.
            if action_bar.dividend:
                for lot in open_lots:
                    if lot.symbol == symbol:
                        cash_delta = lot.qty * action_bar.dividend
                        if lot.side == "short":
                            cash_delta = -cash_delta
                        cash = money(cash + cash_delta)
                        lot.dividend_cash += cash_delta
                if day != dates[0] and symbol in benchmark_shares:
                    dividend_cash = money(benchmark_shares[symbol] * action_bar.dividend)
                    reinvest_fill = slipped_price(
                        action_bar.close, "long", entry=True, slippage_bps=config.slippage_bps
                    )
                    reinvest_qty = shares_down(dividend_cash / (reinvest_fill * (Decimal("1") + fee_rate)))
                    reinvest_notional = money(reinvest_qty * reinvest_fill)
                    reinvest_fee = money(reinvest_notional * fee_rate)
                    benchmark_shares[symbol] += reinvest_qty
                    benchmark_cash = money(benchmark_cash + dividend_cash - reinvest_notional - reinvest_fee)

        still_open: list[_OpenLot] = []
        for lot in open_lots:
            today = index_of[lot.symbol].get(day)
            due = today is not None and today == lot.exit_index
            if today is None or not (due or lot.pending_exit):
                still_open.append(lot)
                continue
            exit_reason = EXIT_HORIZON if due else lot.pending_exit
            exit_close = grouped[lot.symbol][today].close
            exit_fill = slipped_price(exit_close, lot.side, entry=False, slippage_bps=config.slippage_bps)
            proceeds = money(lot.qty * exit_fill)
            exit_fee = money(proceeds * fee_rate)
            if lot.side == "long":
                cash = money(cash + proceeds - exit_fee)
                pnl = money(proceeds - money(lot.qty * lot.entry_fill) - lot.entry_fee - exit_fee + lot.dividend_cash)
            else:
                cash = money(cash - proceeds - exit_fee)
                pnl = money(money(lot.qty * lot.entry_fill) - proceeds - lot.entry_fee - exit_fee + lot.dividend_cash)
            closed.append(
                LotResult(
                    signal_id=lot.signal_id,
                    symbol=lot.symbol,
                    side=lot.side,
                    qty=lot.qty,
                    entry_date=lot.entry_date,
                    entry_close=lot.entry_close,
                    entry_fill=lot.entry_fill,
                    entry_fee=lot.entry_fee,
                    exit_date=day,
                    exit_close=exit_close,
                    exit_fill=exit_fill,
                    exit_fee=exit_fee,
                    pnl=pnl,
                    status="closed",
                    exit_reason=exit_reason,
                )
            )
            previous = scores[lot.signal_id]
            scores[lot.signal_id] = SignalScore(lot.signal_id, "closed", previous.hit, previous.actual_return, None)
        open_lots = still_open

        for plan in entries_on.get(day, []):
            scale: Decimal | None = Decimal("1")
            blocked = None
            if policy is not None and breaker is not None:
                blocked = breaker.block_reason
                if blocked is None and policy.max_open_positions is not None and len(open_lots) >= policy.max_open_positions:
                    blocked = REJECT_MAX_POSITIONS
                if blocked is None and policy.target_volatility is not None:
                    # Closes strictly before the fill session: the fill close is not known when sizing.
                    end = plan.entry_index
                    start = max(0, end - policy.volatility_lookback - 1)
                    closes = [bar.close for bar in grouped[plan.signal.symbol][start:end]]
                    scale = volatility_scale(policy, closes, config.trading_days)
                    if scale is None:
                        blocked = REJECT_NO_VOLATILITY
            opened = None
            if blocked is None:
                opened = _try_open(config, plan, grouped, cash, open_lots, day, fee_rate, ffill, scale)
            if opened is None:
                previous = scores[plan.signal.signal_id]
                if blocked:
                    reason = blocked
                elif plan.signal.direction == "short" and not config.allow_short:
                    reason = "short positions are disabled by portfolio configuration"
                else:
                    reason = "not enough cash or gross capacity for the minimum position"
                scores[plan.signal.signal_id] = SignalScore(
                    plan.signal.signal_id, "rejected", previous.hit, previous.actual_return, reason
                )
                continue
            lot, cash = opened
            if cash < 0:
                raise SimPortfolioError("Long entry drove simulated cash negative.")
            open_lots.append(lot)
            previous = scores[plan.signal.signal_id]
            scores[plan.signal.signal_id] = SignalScore(
                plan.signal.signal_id, "open", previous.hit, previous.actual_return, None
            )

        equity, gross = _mark(cash, open_lots, ffill, day)
        bench = _benchmark_equity(benchmark_shares, benchmark_cash, ffill, day)
        marks.append(MarkRow(day, equity, cash, gross, bench))
        if policy is not None and breaker is not None:
            liquidate = breaker.observe(day, equity)
            for lot in open_lots:
                bar_index = index_of[lot.symbol].get(day)
                if lot.pending_exit is None and bar_index is not None:
                    close = grouped[lot.symbol][bar_index].close
                    lot.best_close = max(lot.best_close, close) if lot.side == "long" else min(lot.best_close, close)
                    lot.pending_exit = stop_reason(policy, lot.side, lot.entry_fill, lot.best_close, close)
                if liquidate and lot.pending_exit is None:
                    lot.pending_exit = EXIT_DRAWDOWN

    open_results = [
        LotResult(
            signal_id=lot.signal_id,
            symbol=lot.symbol,
            side=lot.side,
            qty=lot.qty,
            entry_date=lot.entry_date,
            entry_close=lot.entry_close,
            entry_fill=lot.entry_fill,
            entry_fee=lot.entry_fee,
            exit_date=None,
            exit_close=None,
            exit_fill=None,
            exit_fee=None,
            pnl=None,
            status="open",
        )
        for lot in open_lots
    ]
    lots = tuple(sorted([*closed, *open_results], key=lambda lot: (lot.entry_date, lot.signal_id)))
    ordered_scores = tuple(scores[signal.signal_id] for signal in ordered_signals if signal.signal_id in scores)
    return SimResult(cash, lots, tuple(marks), ordered_scores)


def _try_open(config, plan, grouped, cash, open_lots, day, fee_rate, ffill, scale=Decimal("1")):
    signal = plan.signal
    if signal.direction == "short" and not config.allow_short:
        return None
    close = grouped[signal.symbol][plan.entry_index].close
    fill = slipped_price(close, signal.direction, entry=True, slippage_bps=config.slippage_bps)
    equity, gross = _mark(cash, open_lots, ffill, day)
    room = money(equity * config.max_gross_fraction - gross)
    if room <= 0:
        return None
    if config.sizing == SIZING_FIXED:
        target = config.fixed_notional
    else:
        target = equity * config.fraction
    assert target is not None
    target = min(target * scale, room)
    shares = shares_down(target / close)
    if shares <= 0:
        return None
    if signal.direction == "long":
        shares, _notional, fee = _fit_long(shares, fill, fee_rate, cash)
        if shares <= 0:
            return None
        exposure = money(shares * close)
        if exposure > room + CENT:
            shares = shares_down(room / close)
            shares, _notional, fee = _fit_long(shares, fill, fee_rate, cash)
            if shares <= 0:
                return None
        cash_out = money(shares * fill)
        fee = money(cash_out * fee_rate)
        if cash_out + fee > cash:
            return None
        new_cash = money(cash - cash_out - fee)
    else:
        exposure = money(shares * close)
        if exposure > room + CENT:
            shares = shares_down(room / close)
            if shares <= 0:
                return None
        proceeds = money(shares * fill)
        fee = money(proceeds * fee_rate)
        if proceeds < fee:
            return None
        new_cash = money(cash + proceeds - fee)
    lot = _OpenLot(
        signal_id=signal.signal_id,
        symbol=signal.symbol,
        side=signal.direction,
        qty=shares,
        entry_date=day,
        entry_close=close,
        entry_fill=fill,
        entry_fee=fee,
        exit_index=plan.exit_index,
        best_close=close,
    )
    return lot, new_cash


def _mark(cash: Decimal, lots: list[_OpenLot], ffill: dict, day: date) -> tuple[Decimal, Decimal]:
    equity = cash
    gross = Decimal("0")
    for lot in lots:
        price = ffill[lot.symbol](day)
        if price is None:
            raise SimPortfolioError(f"No price to mark {lot.symbol} on {day.isoformat()}.")
        signed = lot.qty if lot.side == "long" else -lot.qty
        equity += signed * price
        gross += lot.qty * price
    return money(equity), money(gross)


def _benchmark_holdings(config: SimConfig, symbols: list[str], grouped, ffill, start: date):
    available = [symbol for symbol in symbols if ffill[symbol](start) is not None and start in {bar.date for bar in grouped[symbol]}]
    if not available:
        return {}, config.starting_cash
    symbol_count = Decimal(len(available))
    if config.sizing == SIZING_FRACTION:
        per_symbol_fraction = config.fraction
    else:
        per_symbol_fraction = config.fixed_notional / config.starting_cash
    # The simulator sizes each symbol independently, subject to the portfolio
    # gross-exposure cap. Match that aggregate initial exposure in buy-and-hold.
    allocation_fraction = min(per_symbol_fraction * symbol_count, config.max_gross_fraction)
    allocated_capital = money(config.starting_cash * allocation_fraction)
    budget = allocated_capital / symbol_count
    fee_rate = config.fee_bps / BPS
    holdings: dict[str, Decimal] = {}
    cash_left = config.starting_cash
    for symbol in available:
        close = next(bar.close for bar in grouped[symbol] if bar.date == start)
        fill = slipped_price(close, "long", entry=True, slippage_bps=config.slippage_bps)
        shares = shares_down(budget / (fill * (Decimal("1") + fee_rate)))
        shares, notional, fee = _fit_long(shares, fill, fee_rate, budget)
        if shares <= 0:
            continue
        holdings[symbol] = shares
        cash_left = money(cash_left - notional - fee)
    return holdings, cash_left


def _benchmark_equity(holdings: dict[str, Decimal], cash: Decimal, ffill: dict, day: date) -> Decimal:
    equity = cash
    for symbol, shares in holdings.items():
        price = ffill[symbol](day)
        if price is None:
            raise SimPortfolioError(f"No benchmark price for {symbol}.")
        equity += shares * price
    return money(equity)
