"""Caller-supplied daily prices. Nothing in this module fetches market data."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

from .errors import SimPortfolioError

_SYMBOL = re.compile(r"[A-Z][A-Z0-9.-]{0,14}")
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
        raise SimPortfolioError("Price dates must be calendar dates, not timestamps.")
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
    """One trading row. ``close`` is the only price the simulator executes against."""

    date: date
    close: Decimal
    symbol: str

    def __post_init__(self) -> None:
        day = _date(self.date)
        close = _decimal(self.close, "close")
        if close <= 0:
            raise SimPortfolioError("Prices must be positive.")
        symbol = str(self.symbol).strip().upper()
        if not _SYMBOL.fullmatch(symbol):
            raise SimPortfolioError("Invalid symbol. Example: AAPL or BRK.B.")
        object.__setattr__(self, "date", day)
        object.__setattr__(self, "close", close)
        object.__setattr__(self, "symbol", symbol)


def load_prices_csv(path: Path, symbol: str | None = None) -> list[PriceBar]:
    """Read local OHLC-like CSV. Required columns: ``date``, ``close``.

    ``symbol`` may be a column. When it is absent, pass ``symbol``. Extra
    columns such as ``open`` and ``raw_close`` are ignored. This function only
    reads the given file.
    """

    path = Path(path)
    if not path.is_file():
        raise SimPortfolioError("Price CSV was not found.")
    if path.stat().st_size > _MAX_CSV_BYTES:
        raise SimPortfolioError("Price CSV is larger than the 2 MB limit.")
    default_symbol = symbol.strip().upper() if symbol else None
    if default_symbol is not None and not _SYMBOL.fullmatch(default_symbol):
        raise SimPortfolioError("Invalid symbol. Example: AAPL or BRK.B.")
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
                bar = PriceBar(date=row["date"], close=row["close"], symbol=bar_symbol)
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
