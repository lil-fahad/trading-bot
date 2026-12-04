"""Causal cleaning for gaps, holidays, outliers, and thin volume."""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from .errors import ForecastError

SAUDI_WEEKDAYS = {6, 0, 1, 2, 3}  # Sunday through Thursday
US_WEEKDAYS = {0, 1, 2, 3, 4}


@dataclass(frozen=True)
class SessionFrame:
    dates: tuple[str, ...]
    closes: tuple[float, ...]
    volumes: tuple[float | None, ...]
    filled: tuple[bool, ...]
    low_liquidity: tuple[bool | None, ...]


@dataclass(frozen=True)
class CleanedContext:
    prices: tuple[float, ...]
    lower: float
    upper: float
    clipped: bool


def is_session(day: date, market: str = "saudi", holidays: set[str] | None = None) -> bool:
    if day.isoformat() in (holidays or set()):
        return False
    if market == "saudi":
        return day.weekday() in SAUDI_WEEKDAYS
    if market == "us":
        return day.weekday() in US_WEEKDAYS
    raise ForecastError("market must be saudi or us.")


def session_frame(rows: list[dict], market: str = "saudi", holidays: set[str] | None = None) -> SessionFrame:
    """Forward-fill missing sessions. Weekends and holidays are not sessions.

    A filled day copies the previous close and records volume 0. It does not
    look at a later print. Leading dates before the first real session are dropped.
    """
    holiday_set = set(holidays or ())
    by_day: dict[date, dict] = {}
    for row in rows:
        day = _parse_date(row.get("date"))
        if not is_session(day, market, holiday_set):
            continue
        close = float(row["close"])
        if not math.isfinite(close) or close <= 0:
            raise ForecastError("Close prices must be finite and positive.")
        volume = row.get("volume")
        parsed_volume = None if volume in (None, "") else float(volume)
        by_day[day] = {"close": close, "volume": parsed_volume}
    if not by_day:
        raise ForecastError("No session rows were found.")
    first, last = min(by_day), max(by_day)
    dates: list[str] = []
    closes: list[float] = []
    volumes: list[float | None] = []
    filled: list[bool] = []
    day = first
    last_close: float | None = None
    while day <= last:
        if is_session(day, market, holiday_set):
            if day in by_day:
                last_close = by_day[day]["close"]
                dates.append(day.isoformat())
                closes.append(last_close)
                volumes.append(by_day[day]["volume"])
                filled.append(False)
            elif last_close is not None:
                dates.append(day.isoformat())
                closes.append(last_close)
                volumes.append(0.0)
                filled.append(True)
        day += timedelta(days=1)
    flags = low_liquidity_flags(volumes)
    return SessionFrame(tuple(dates), tuple(closes), tuple(volumes), tuple(filled), tuple(flags))


def low_liquidity_flags(volumes: list[float | None], window: int = 20, ratio: float = 0.25) -> list[bool | None]:
    """Flag a bar when its volume is zero or below `ratio` times the trailing median.

    The trailing window ends at the current bar. Later volume cannot change an
    earlier flag. Missing volume stays None.
    """
    flags: list[bool | None] = []
    for index, volume in enumerate(volumes):
        if volume is None or not math.isfinite(volume):
            flags.append(None)
            continue
        start = max(0, index - window + 1)
        history = [item for item in volumes[start:index + 1] if item is not None and math.isfinite(item)]
        if not history:
            flags.append(None)
            continue
        history.sort()
        median = history[(len(history) - 1) // 2]
        flags.append(volume == 0 or (median > 0 and volume < ratio * median))
    return flags


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ForecastError("Cannot compute a quantile of an empty series.")
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def clean_context(prices: list[float], lower_q: float = 0.01, upper_q: float = 0.99) -> CleanedContext:
    """Winsorize returns using limits from this context only, then rebuild backward.

    The last price is unchanged, so the forecast stays in the units of the latest
    print. A later observation is not part of this list and cannot move the limits.
    """
    values = [float(item) for item in prices]
    if len(values) < 4:
        return CleanedContext(tuple(values), 0.0, 0.0, False)
    returns = [values[index] / values[index - 1] - 1.0 for index in range(1, len(values))]
    lower = quantile(returns, lower_q)
    upper = quantile(returns, upper_q)
    if all(lower <= item <= upper for item in returns):
        return CleanedContext(tuple(values), lower, upper, False)
    clipped = [min(upper, max(lower, item)) for item in returns]
    cleaned = [0.0] * len(values)
    cleaned[-1] = values[-1]
    for index in range(len(values) - 1, 0, -1):
        denom = 1.0 + clipped[index - 1]
        if denom < 1e-6:
            denom = 1e-6
        cleaned[index - 1] = cleaned[index] / denom
    if any(not math.isfinite(item) or item <= 0 for item in cleaned):
        raise ForecastError("Winsorized prices must stay finite and positive.")
    return CleanedContext(tuple(cleaned), lower, upper, True)


def load_price_csv(path: Path, symbol: str | None = None) -> list[dict]:
    """Read date,close rows. Optional columns are symbol and volume."""
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        if reader.fieldnames is None:
            raise ForecastError("The CSV needs a header row.")
        fields = {(name or "").strip().lower(): name for name in reader.fieldnames}
        date_key = fields.get("date")
        close_key = fields.get("close")
        if not date_key or not close_key:
            raise ForecastError("The CSV needs date and close columns.")
        symbol_key = fields.get("symbol")
        volume_key = fields.get("volume")
        wanted = symbol.upper() if symbol else None
        rows = []
        for raw in reader:
            if wanted and symbol_key:
                if str(raw.get(symbol_key, "")).strip().upper() != wanted:
                    continue
            volume = raw.get(volume_key) if volume_key else None
            rows.append({
                "date": str(raw.get(date_key, "")).strip(),
                "close": raw.get(close_key),
                "volume": None if volume is None or str(volume).strip() == "" else volume,
                "symbol": wanted or (str(raw.get(symbol_key, "")).strip().upper() if symbol_key else ""),
            })
    if not rows:
        raise ForecastError("The CSV has no rows for that symbol.")
    return rows


def _parse_date(value) -> date:
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(text[:10], fmt).date()
        except ValueError:
            continue
    raise ForecastError("Dates must look like YYYY-MM-DD.")
