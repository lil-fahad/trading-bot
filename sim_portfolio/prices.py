"""Caller-supplied daily prices. Nothing in this module fetches market data."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

from .errors import SimPortfolioError
from .market import normalize_symbol, require_nyse_session

_MAX_CSV_BYTES = 2_000_000


def _decimal(value: object, field: str) -> Decimal:
    if isinstance(value, float) or isinstance(value, bool):
        raise SimPortfolioError(f"{field} must be a decimal string or integer, not a binary float.")
    try:
        number = Decimal(str(value).strip())
    except Exception:
        raise SimPortfolioError(f"{field} is not a finite decimal.") from None
    if not number.is_finite():
        raise SimPortfolioError(f"{field} is not a finite decimal.")
    return number


def _date(value: object) -> date:
    if isinstance(value, datetime):
        raise SimPortfolioError("Price dates must be NYSE session dates, not timestamps.")
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip())
        except ValueError:
            raise SimPortfolioError("Price date must be an ISO date.") from None
    raise SimPortfolioError("Price date must be an ISO date.")


@dataclass(frozen=True)
class PriceBar:
    """One NYSE session with a split-adjusted, dividend-unadjusted close.

    ``split_ratio`` records the ex-date action for provenance; it is not applied
    to quantity because the normalized close series already reflects splits.
    ``date`` is the America/New_York session date, not a timestamp.
    """

    date: date
    close: Decimal
    symbol: str
    dividend: Decimal = Decimal("0")
    split_ratio: Decimal = Decimal("1")

    def __post_init__(self) -> None:
        day = _date(self.date)
        close = _decimal(self.close, "close")
        if close <= 0:
            raise SimPortfolioError("Prices must be positive.")
        symbol = normalize_symbol(self.symbol)
        dividend = _decimal(self.dividend, "dividend")
        split_ratio = _decimal(self.split_ratio, "split_ratio")
        if dividend < 0:
            raise SimPortfolioError("Dividends cannot be negative.")
        if split_ratio <= 0:
            raise SimPortfolioError("Split ratios must be positive.")
        day = require_nyse_session(day, what="Price date")
        object.__setattr__(self, "date", day)
        object.__setattr__(self, "close", close)
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "dividend", dividend)
        object.__setattr__(self, "split_ratio", split_ratio)


def load_prices_csv(path: Path, symbol: str | None = None) -> list[PriceBar]:
    """Read local CSV with split-adjusted close and optional corporate actions.

    Required columns are ``date`` and ``close``; close must be split-adjusted
    but not dividend-adjusted. ``dividend`` is cash per split-adjusted share,
    and ``split_ratio`` is recorded as metadata only. ``symbol`` may be a
    column or supplied as an argument. Dates must be NYSE sessions.
    """

    path = Path(path)
    if not path.is_file():
        raise SimPortfolioError("Price CSV was not found.")
    if path.stat().st_size > _MAX_CSV_BYTES:
        raise SimPortfolioError("Price CSV is larger than the 2 MB limit.")
    default_symbol = normalize_symbol(symbol) if symbol else None
    bars: list[PriceBar] = []
    seen: set[tuple[str, date]] = set()
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "date" not in reader.fieldnames or "close" not in reader.fieldnames:
                raise SimPortfolioError("Price CSV needs date and close columns.")
            has_symbol = "symbol" in reader.fieldnames
            if not has_symbol and default_symbol is None:
                raise SimPortfolioError("Price CSV needs a symbol column or a symbol argument.")
            for row in reader:
                if not row or not (row.get("date") or "").strip():
                    continue
                bar_symbol = (row.get("symbol") or default_symbol or "").strip()
                bar = PriceBar(date=row["date"], close=row["close"], symbol=bar_symbol,
                               dividend=row.get("dividend") or "0",
                               split_ratio=row.get("split_ratio") or "1")
                key = (bar.symbol, bar.date)
                if key in seen:
                    raise SimPortfolioError(f"Duplicate price row for {bar.symbol} on {bar.date.isoformat()}.")
                seen.add(key)
                bars.append(bar)
    except SimPortfolioError:
        raise
    except (OSError, csv.Error, KeyError, UnicodeError):
        raise SimPortfolioError("Price CSV could not be read.") from None
    if not bars:
        raise SimPortfolioError("Price CSV has no rows.")
    return bars


def load_signals_csv(path: Path):
    """Read local signal CSV. See ``signal_from_mapping`` for columns."""

    from .signals import signal_from_mapping

    path = Path(path)
    if not path.is_file():
        raise SimPortfolioError("Signal CSV was not found.")
    if path.stat().st_size > _MAX_CSV_BYTES:
        raise SimPortfolioError("Signal CSV is larger than the 2 MB limit.")
    signals = []
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or [])
            if "horizon" not in fields and "horizon_sessions" not in fields:
                raise SimPortfolioError("Signal CSV needs a horizon column.")
            if "as_of" not in fields and "date" not in fields:
                raise SimPortfolioError("Signal CSV needs an as_of column.")
            for row in reader:
                if not row or not any((value or "").strip() for value in row.values()):
                    continue
                signals.append(signal_from_mapping(row))
    except SimPortfolioError:
        raise
    except (OSError, csv.Error, UnicodeError):
        raise SimPortfolioError("Signal CSV could not be read.") from None
    if not signals:
        raise SimPortfolioError("Signal CSV has no rows.")
    return signals
