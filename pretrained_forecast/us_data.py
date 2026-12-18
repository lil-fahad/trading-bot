"""Public US daily bars. Providers are optional and are never used by the bot.

Yahoo Finance data is requested with auto_adjust=True. Stooq remains an explicit
legacy option, but callers must not silently fall back between providers.
"""
from __future__ import annotations

import csv
import io
import math
import re
from datetime import date
from pathlib import Path

from .errors import ForecastDependencyError, ForecastError

EXAMPLE_SYMBOLS = ("AAPL", "MSFT", "NVDA")
_TICKER = re.compile(r"[A-Z][A-Z.]{0,9}")


def normalize_ticker(symbol: str) -> str:
    ticker = str(symbol).strip().upper()
    if not _TICKER.fullmatch(ticker):
        raise ForecastError("Use a US ticker such as AAPL, MSFT, or NVDA.")
    return ticker


def stooq_symbol(symbol: str) -> str:
    return normalize_ticker(symbol).lower() + ".us"


def _date_text(value: date | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value.isoformat()
    return date.fromisoformat(str(value)).isoformat()


def parse_daily_bars(text: str, symbol: str) -> list[dict]:
    """Read a Date/Close/Volume table from Stooq or a saved yfinance export."""
    ticker = normalize_ticker(symbol)
    handle = io.StringIO(text.lstrip("\ufeff"))
    reader = csv.DictReader(handle)
    if reader.fieldnames is None:
        raise ForecastError("The download had no header row.")
    fields = {(name or "").strip().lower(): name for name in reader.fieldnames}
    date_key = fields.get("date")
    close_key = fields.get("close") or fields.get("adj close")
    if not date_key or not close_key:
        raise ForecastError("Daily bars need Date and Close columns.")
    volume_key = fields.get("volume")
    rows = []
    for raw in reader:
        close_text = str(raw.get(close_key, "")).strip()
        date_text = str(raw.get(date_key, "")).strip()
        if not date_text or not close_text or close_text.lower() == "null":
            continue
        try:
            close_value = float(close_text)
        except (TypeError, ValueError):
            raise ForecastError(f"Invalid close value for {ticker}.") from None
        if not math.isfinite(close_value) or close_value <= 0:
            raise ForecastError(f"Non-positive or non-finite close value for {ticker}.")
        try:
            normalized_day = date.fromisoformat(date_text[:10]).isoformat()
        except ValueError:
            raise ForecastError(f"Invalid daily date for {ticker}.") from None
        volume = None
        if volume_key:
            volume_text = str(raw.get(volume_key, "")).strip()
            if volume_text and volume_text.lower() != "null":
                volume = volume_text
        rows.append({
            "date": normalized_day,
            "symbol": ticker,
            "close": close_text,
            "volume": volume,
        })
    if not rows:
        raise ForecastError(f"No daily rows were found for {ticker}.")
    return rows


def write_bars_csv(path: Path, rows: list[dict]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("date", "symbol", "close", "volume"))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "date": row["date"],
                "symbol": row["symbol"],
                "close": row["close"],
                "volume": "" if row.get("volume") is None else row["volume"],
            })


def fetch_stooq(symbol: str) -> list[dict]:
    """Download daily bars from the legacy Stooq CSV endpoint.

    Stooq access may be challenged or denied. Use only when explicitly selected.
    """
    import urllib.request

    ticker = normalize_ticker(symbol)
    url = "https://stooq.com/q/d/l/?s=" + stooq_symbol(ticker) + "&i=d"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; trading-bot/1.0)", "Accept": "text/csv,*/*"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = response.read().decode("utf-8")
    except OSError as exc:
        raise ForecastError(f"Stooq download failed for {ticker}.") from exc
    return parse_daily_bars(payload, ticker)


def fetch_yfinance(
    symbol: str,
    start: date | str | None = None,
    end: date | str | None = None,
) -> list[dict]:
    """Download adjusted daily USD bars for an explicit date range.

    yfinance is imported only when this adapter is called. No provider fallback
    occurs here. End follows Yahoo's exclusive-end convention.
    """
    ticker = normalize_ticker(symbol)
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ForecastDependencyError(
            "yfinance is not installed. Install requirements-market-data.txt."
        ) from exc

    start_text = _date_text(start)
    end_text = _date_text(end)
    try:
        history_args = {
            "interval": "1d",
            "auto_adjust": True,
            "actions": False,
        }
        if start_text is not None:
            history_args["start"] = start_text
        if end_text is not None:
            history_args["end"] = end_text
        if start_text is None and end_text is None:
            history_args["period"] = "5y"
        frame = yf.Ticker(ticker).history(**history_args)
    except Exception as exc:
        raise ForecastError(f"Yahoo Finance download failed for {ticker}.") from exc

    if frame is None or getattr(frame, "empty", True):
        raise ForecastError(f"Yahoo Finance returned no daily rows for {ticker}.")

    lines = ["Date,Close,Volume"]
    try:
        for stamp, row in frame.iterrows():
            close = row.get("Close")
            volume = row.get("Volume")
            if close is None:
                continue
            close_value = float(close)
            if not math.isfinite(close_value) or close_value <= 0:
                raise ForecastError(f"Yahoo Finance returned an invalid close for {ticker}.")
            day = str(stamp)[:10]
            lines.append(f"{day},{close_value:.12g},{'' if volume is None else volume}")
    except ForecastError:
        raise
    except Exception as exc:
        raise ForecastError(f"Yahoo Finance returned malformed daily bars for {ticker}.") from exc
    if len(lines) == 1:
        raise ForecastError(f"Yahoo Finance returned no valid daily rows for {ticker}.")
    rows = parse_daily_bars("\n".join(lines), ticker)
    if start_text and any(row["date"] < start_text for row in rows):
        raise ForecastError(f"Yahoo Finance returned rows before the requested start for {ticker}.")
    if end_text and any(row["date"] >= end_text for row in rows):
        raise ForecastError(f"Yahoo Finance returned rows after the requested end for {ticker}.")
    return rows


def fetch_us_daily(
    symbol: str,
    source: str = "yfinance",
    start: date | str | None = None,
    end: date | str | None = None,
) -> list[dict]:
    if source == "stooq":
        return fetch_stooq(symbol)
    if source == "yfinance":
        return fetch_yfinance(symbol, start=start, end=end)
    raise ForecastError("source must be yfinance or stooq.")
