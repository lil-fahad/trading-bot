"""Risk-free daily proxy retrieval for offline finance research."""
from __future__ import annotations

import math
from datetime import date


def fetch_risk_free(start: date, end: date) -> dict[str, float]:
    """Fetch ^IRX annualized 13-week T-bill yield and convert it to daily rates."""
    import yfinance as yf

    frame = yf.Ticker("^IRX").history(
        start=start.isoformat(), end=end.isoformat(), interval="1d", auto_adjust=False
    )
    if frame is None or frame.empty:
        raise RuntimeError("Yahoo Finance returned no ^IRX 13-week T-bill observations.")
    result: dict[str, float] = {}
    for stamp, row in frame.iterrows():
        raw_yield = row.get("Close")
        # Yahoo's ^IRX series can contain sparse NaN rows. Omit missing rows;
        # date alignment later forward-fills only the most recent prior value.
        if raw_yield is None:
            continue
        try:
            yield_pct = float(raw_yield)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Malformed ^IRX yield observation at {stamp!s}.") from exc
        if math.isnan(yield_pct):
            continue
        if not math.isfinite(yield_pct):
            raise ValueError(f"Invalid ^IRX yield observation at {stamp!s}: {yield_pct!r}.")
        annual_rate = yield_pct / 100.0
        # Negative nominal yields are economically valid; only rates at or
        # below -100% make the effective daily compounding undefined.
        if annual_rate <= -1.0:
            raise ValueError(f"Invalid ^IRX yield observation at {stamp!s}: {yield_pct!r}.")
        result[str(stamp)[:10]] = (1.0 + annual_rate) ** (1.0 / 252.0) - 1.0
    if len(result) < 100:
        raise RuntimeError(
            f"Insufficient valid ^IRX history for the requested benchmark: {len(result)} observations."
        )
    return result
