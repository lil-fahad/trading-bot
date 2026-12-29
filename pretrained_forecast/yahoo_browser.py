"""Browser-driven Yahoo Finance collector.

The browser opens the public Yahoo Finance history page, then reads Yahoo's
public chart response in the same browser session. Prices are parsed
deterministically; no vision model is allowed to invent numeric values.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from urllib.parse import urlencode
from zoneinfo import ZoneInfo
import math

from .errors import ForecastDependencyError, ForecastError
from .us_data import normalize_ticker, parse_daily_bars

_NY = ZoneInfo("America/New_York")
_CHART_HOST = "query1.finance.yahoo.com"


def _as_date(value: date | str | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        raise ForecastError("Yahoo browser date filters must use YYYY-MM-DD.") from None


def _events_by_utc_date(events: dict, ticker: str, event_name: str) -> dict:
    """Index Yahoo chart events by UTC calendar date, not exact quote epoch.

    Yahoo daily quote timestamps are usually the NYSE session open, whereas
    corporate-action event keys can be midnight UTC on the same calendar day.
    Exact epoch matching therefore drops valid dividends and splits.
    """
    if not isinstance(events, dict):
        raise ForecastError(f"Yahoo Finance returned invalid {event_name} events for {ticker}.")
    indexed = {}
    for raw_timestamp, event in events.items():
        try:
            event_day = datetime.fromtimestamp(float(raw_timestamp), tz=timezone.utc).date()
        except (TypeError, ValueError, OverflowError, OSError):
            raise ForecastError(f"Yahoo Finance returned an invalid {event_name} event date for {ticker}.") from None
        if event_day in indexed:
            raise ForecastError(f"Yahoo Finance returned duplicate {event_name} events for {ticker}.")
        if not isinstance(event, dict):
            raise ForecastError(f"Yahoo Finance returned malformed {event_name} event data for {ticker}.")
        indexed[event_day] = event
    return indexed


def parse_yahoo_chart_payload(
    payload: dict,
    symbol: str,
    start: date | str | None = None,
    end: date | str | None = None,
) -> list[dict]:
    """Convert Yahoo chart JSON to normalized daily bars; end is exclusive."""
    ticker = normalize_ticker(symbol)
    start_day, end_day = _as_date(start), _as_date(end)
    chart = payload.get("chart") if isinstance(payload, dict) else None
    if not isinstance(chart, dict) or chart.get("error"):
        raise ForecastError(f"Yahoo Finance returned an error for {ticker}.")
    results = chart.get("result")
    if not isinstance(results, list) or not results or not isinstance(results[0], dict):
        raise ForecastError(f"Yahoo Finance returned no chart result for {ticker}.")
    result = results[0]
    meta = result.get("meta") or {}
    if str(meta.get("symbol", "")).upper() != ticker:
        raise ForecastError(f"Yahoo Finance response symbol does not match {ticker}.")
    if str(meta.get("currency", "")).upper() != "USD":
        raise ForecastError(f"Yahoo Finance returned non-USD data for {ticker}; USD is required.")

    timestamps = result.get("timestamp") or []
    indicators = result.get("indicators") or {}
    quotes = indicators.get("quote") or []
    if not timestamps or not quotes or not isinstance(quotes[0], dict):
        raise ForecastError(f"Yahoo Finance returned no valid daily rows for {ticker}.")
    quote = quotes[0]
    closes, volumes = quote.get("close") or [], quote.get("volume") or []
    events = result.get("events") or {}
    dividends = _events_by_utc_date(events.get("dividends") or {}, ticker, "dividend")
    splits = _events_by_utc_date(events.get("splits") or {}, ticker, "split")

    lines = ["Date,Close,Volume,Dividends,Stock Splits"]
    for index, timestamp in enumerate(timestamps):
        try:
            session = datetime.fromtimestamp(float(timestamp), tz=_NY).date()
        except (TypeError, ValueError, OverflowError, OSError):
            raise ForecastError(f"Yahoo Finance returned an invalid timestamp for {ticker}.") from None
        if start_day and session < start_day:
            continue
        if end_day and session >= end_day:
            continue
        close = closes[index] if index < len(closes) else None
        if close is None:
            continue
        try:
            close_value = float(close)
        except (TypeError, ValueError):
            raise ForecastError(f"Yahoo Finance returned an invalid close for {ticker}.") from None
        if not math.isfinite(close_value) or close_value <= 0:
            raise ForecastError(f"Yahoo Finance returned an invalid close for {ticker}.")
        volume = volumes[index] if index < len(volumes) else None
        try:
            if volume is None:
                volume_text = ""
            else:
                if isinstance(volume, bool):
                    raise ValueError("invalid volume")
                volume_value = float(volume)
                if not math.isfinite(volume_value) or volume_value < 0 or not volume_value.is_integer():
                    raise ValueError("invalid volume")
                volume_text = str(int(volume_value))
            event_day = datetime.fromtimestamp(float(timestamp), tz=timezone.utc).date()
            dividend_event = dividends.get(event_day) or {}
            split_event = splits.get(event_day) or {}
            dividend = float(dividend_event.get("amount", 0) or 0)
            numerator = float(split_event.get("numerator", 0) or 0)
            denominator = float(split_event.get("denominator", 0) or 0)
            if not math.isfinite(dividend) or dividend < 0:
                raise ValueError("invalid dividend")
            if not math.isfinite(numerator) or not math.isfinite(denominator) or numerator < 0 or denominator < 0:
                raise ValueError("invalid split")
            split_ratio = numerator / denominator if numerator and denominator else 0
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            raise ForecastError(f"Yahoo Finance returned invalid volume or corporate actions for {ticker}.") from None
        lines.append(
            f"{session.isoformat()},{close_value:.12g},"
            f"{volume_text},{dividend:.12g},{split_ratio:.12g}"
        )

    if len(lines) == 1:
        raise ForecastError(f"Yahoo Finance returned no valid daily rows for {ticker}.")
    rows = parse_daily_bars("\n".join(lines), ticker)
    rows.sort(key=lambda row: row["date"])
    if len({row["date"] for row in rows}) != len(rows):
        raise ForecastError(f"Yahoo Finance returned duplicate daily dates for {ticker}.")
    return rows


def fetch_yahoo_browser(
    symbol: str,
    start: date | str | None = None,
    end: date | str | None = None,
    *,
    timeout_ms: int = 45000,
    headless: bool = True,
) -> list[dict]:
    """Open Yahoo Finance in Chromium and collect its chart data in that session.

    Requires the optional Playwright package and its Chromium browser binary.
    Yahoo may throttle or deny automated requests; failures are explicit.
    """
    ticker = normalize_ticker(symbol)
    start_day, end_day = _as_date(start), _as_date(end)
    if start_day and end_day and end_day <= start_day:
        raise ForecastError("Yahoo browser end date must be after start date.")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise ForecastDependencyError(
            "Install requirements-market-data.txt and run 'python -m playwright install chromium'."
        ) from exc

    period1 = int(datetime.combine(start_day or date(1970, 1, 1), datetime.min.time(), tzinfo=_NY).timestamp())
    period2 = int(datetime.combine(end_day or date.today(), datetime.min.time(), tzinfo=_NY).timestamp())
    query = urlencode({"period1": period1, "period2": period2, "interval": "1d", "events": "div,splits"})
    history_url = f"https://finance.yahoo.com/quote/{ticker}/history/"
    chart_url = f"https://{_CHART_HOST}/v8/finance/chart/{ticker}?{query}"

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=headless)
            try:
                context = browser.new_context(locale="en-US", timezone_id="America/New_York")
                page = context.new_page()
                page.set_default_navigation_timeout(timeout_ms)
                page.goto(history_url, wait_until="domcontentloaded", timeout=timeout_ms)
                if "yahoo.com" not in page.url:
                    raise ForecastError("Yahoo Finance redirected the browser outside its expected domain.")
                response = page.goto(chart_url, wait_until="domcontentloaded", timeout=timeout_ms)
                if response is None or not response.ok:
                    status = "no response" if response is None else str(response.status)
                    raise ForecastError(f"Yahoo Finance chart request failed for {ticker} ({status}).")
                payload = response.json()
                return parse_yahoo_chart_payload(payload, ticker, start=start_day, end=end_day)
            finally:
                browser.close()
    except ForecastError:
        raise
    except Exception as exc:
        raise ForecastError(f"Yahoo Finance browser collection failed for {ticker}.") from exc
