"""Public US daily bars in USD. Stooq needs no key. yfinance is an optional extra.

These helpers write a local CSV. They are not called by the bot, the evaluator,
or the tests. Nothing here places an order.
"""
from __future__ import annotations

import csv
import io
import re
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
        volume = None
        if volume_key:
            volume_text = str(raw.get(volume_key, "")).strip()
            if volume_text and volume_text.lower() != "null":
                volume = volume_text
        rows.append({
            "date": date_text[:10],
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
    """Download daily USD bars from the public Stooq CSV. No API key."""
    import urllib.request
    ticker = normalize_ticker(symbol)
    url = "https://stooq.com/q/d/l/?s=" + stooq_symbol(ticker) + "&i=d"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            payload = response.read().decode("utf-8")
    except OSError as exc:
        raise ForecastError(f"Stooq download failed for {ticker}.") from exc
    return parse_daily_bars(payload, ticker)


def fetch_yfinance(symbol: str) -> list[dict]:
    """Download daily USD bars with yfinance. Install the us-data extra first."""
    ticker = normalize_ticker(symbol)
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ForecastDependencyError(
            "yfinance is not installed. Use --source stooq, or pip install yfinance."
        ) from exc
    frame = yf.Ticker(ticker).history(period="5y", interval="1d", auto_adjust=True)
    if frame is None or getattr(frame, "empty", True):
        raise ForecastError(f"yfinance returned no daily rows for {ticker}.")
    lines = ["Date,Close,Volume"]
    for stamp, row in frame.iterrows():
        day = str(stamp)[:10]
        lines.append(f"{day},{row['Close']},{row['Volume']}")
    return parse_daily_bars("\n".join(lines), ticker)


def fetch_us_daily(symbol: str, source: str = "stooq") -> list[dict]:
    if source == "stooq":
        return fetch_stooq(symbol)
    if source == "yfinance":
        return fetch_yfinance(symbol)
    raise ForecastError("source must be stooq or yfinance.")
