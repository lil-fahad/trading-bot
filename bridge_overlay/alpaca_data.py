"""Read-only Alpaca market data for the paper options desk.

Only ``data.alpaca.markets`` is contacted and only with GET. This module has no
order route. The free ``indicative`` feed is derived from real quotes but is not
the official market; ``opra`` is, and needs a paid subscription.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import httpx

BASE = "https://data.alpaca.markets"
FEEDS = ("indicative", "opra")
MAX_QUOTE_AGE_SECONDS = 20 * 60
MAX_PAGES = 5
# SPX weeklies trade under their own root and are the ones that settle at the close.
ROOTS = {"SPY": "SPY", "SPX": "SPXW"}
_OCC = re.compile(r"^([A-Z]{1,6})(\d{6})([CP])(\d{8})$")


class AlpacaDataError(ValueError):
    """A safe message. It never holds a key, a header, or a response body."""


@dataclass(frozen=True)
class OptionQuote:
    contract: str
    strike: float
    bid: float
    ask: float
    delta: float | None
    iv: float | None


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _time(value) -> datetime | None:
    try:
        # Alpaca sends nanoseconds; Python keeps six digits.
        moment = datetime.fromisoformat(re.sub(r"(\.\d{6})\d+", r"\1", str(value)).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else None


class AlpacaData:
    def __init__(self, key_id: str, secret: str, feed: str = "indicative", client: httpx.AsyncClient | None = None):
        if not key_id or not secret:
            raise AlpacaDataError("Set both ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY.")
        if feed not in FEEDS:
            raise AlpacaDataError("ALPACA_OPTIONS_FEED must be indicative or opra.")
        self.feed = feed
        self._headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}
        self.client = client or httpx.AsyncClient(timeout=12, follow_redirects=False, trust_env=False)

    async def _get(self, path: str, params: dict) -> dict:
        try:
            response = await self.client.get(BASE + path, params=params, headers=self._headers)
        except httpx.HTTPError as exc:
            raise AlpacaDataError(f"Alpaca is unreachable ({exc.__class__.__name__}).") from None
        if response.status_code in {401, 403}:
            raise AlpacaDataError("Alpaca refused the keys or the chosen feed.")
        if response.status_code != 200:
            raise AlpacaDataError(f"Alpaca returned HTTP {response.status_code}.")
        try:
            payload = response.json()
        except ValueError:
            raise AlpacaDataError("Alpaca returned an unreadable response.") from None
        if not isinstance(payload, dict):
            raise AlpacaDataError("Alpaca returned an unexpected response.")
        return payload

    async def chain(self, symbol: str, kind: str, expiry: str, low: float, high: float, now: datetime) -> list[OptionQuote]:
        """Tradeable, fresh quotes for one expiry and side. Unusable ones are dropped."""
        root, found = ROOTS[symbol], []
        params = {"feed": self.feed, "type": kind, "expiration_date": expiry, "root_symbol": root,
                  "strike_price_gte": f"{low:g}", "strike_price_lte": f"{high:g}", "limit": 1000}
        for _ in range(MAX_PAGES):
            payload = await self._get(f"/v1beta1/options/snapshots/{symbol}", params)
            for contract, row in (payload.get("snapshots") or {}).items():
                quote = self._parse(contract, row, root, kind, expiry, now)
                if quote and low <= quote.strike <= high:
                    found.append(quote)
            if not payload.get("next_page_token"):
                return sorted(found, key=lambda item: item.strike)
            params = {**params, "page_token": payload["next_page_token"]}
        raise AlpacaDataError("Alpaca returned too many pages.")

    async def quote(self, symbol: str, kind: str, strike: float, expiry: str, now: datetime) -> OptionQuote | None:
        rows = await self.chain(symbol, kind, expiry, strike, strike, now)
        return rows[0] if rows else None

    @staticmethod
    def _parse(contract, row, root: str, kind: str, expiry: str, now: datetime) -> OptionQuote | None:
        match = _OCC.fullmatch(str(contract))
        if not match or not isinstance(row, dict):
            return None
        day = f"20{match[2][:2]}-{match[2][2:4]}-{match[2][4:]}"
        if match[1] != root or day != expiry or match[3] != kind[0].upper():
            return None
        latest = row.get("latestQuote") or {}
        bid, ask, moment = _number(latest.get("bp")), _number(latest.get("ap")), _time(latest.get("t"))
        if bid is None or ask is None or moment is None or bid < 0 or ask <= 0 or bid > ask:
            return None
        if not -60 <= (now - moment).total_seconds() <= MAX_QUOTE_AGE_SECONDS:
            return None
        delta = _number((row.get("greeks") or {}).get("delta"))
        iv = _number(row.get("impliedVolatility"))
        return OptionQuote(contract, int(match[4]) / 1000, bid, ask,
                           delta if delta is not None and 0 < abs(delta) <= 1 else None, iv if iv and iv > 0 else None)

    async def bars(self, symbol: str, start: datetime) -> list[tuple[int, float]]:
        """Five-minute IEX closes since ``start`` as (unix time, close)."""
        payload = await self._get(f"/v2/stocks/{symbol}/bars", {
            "timeframe": "5Min", "feed": "iex", "adjustment": "raw", "limit": 1000, "sort": "asc",
            "start": start.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
        out = []
        for row in payload.get("bars") or []:
            moment, close = _time(row.get("t")), _number(row.get("c"))
            if moment and close and close > 0 and moment >= start - timedelta(seconds=1):
                out.append((int(moment.timestamp()), close))
        return out

    async def close(self) -> None:
        await self.client.aclose()
