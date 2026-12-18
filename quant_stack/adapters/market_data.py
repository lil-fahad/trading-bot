"""Yahoo Finance historical-data adapter with strict NYSE session validation."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone, date
from decimal import Decimal
from hashlib import sha256

from ..contracts import DataProvenance, MarketBar, MarketHistory, QuantRunRequest
from ..errors import DataQualityError, OptionalDependencyError


class YahooFinanceDailyAdapter:
    """Load adjusted USD daily bars; yfinance remains a lazy optional dependency."""

    def load(self, request: QuantRunRequest) -> MarketHistory:
        try:
            from pretrained_forecast.us_data import fetch_us_daily
            from sim_portfolio.market import nyse_sessions
        except ImportError as exc:
            raise OptionalDependencyError(
                "Install requirements-market-data.txt and requirements-sim.txt for Yahoo/NYSE adapters."
            ) from exc

        end_exclusive = request.end + timedelta(days=1)
        rows = fetch_us_daily(
            request.symbol,
            source="yfinance",
            start=request.start,
            end=end_exclusive,
        )
        normalized = sorted(rows, key=lambda row: row["date"])
        days = [date.fromisoformat(str(row["date"])[:10]) for row in normalized]
        if len(days) != len(set(days)):
            raise DataQualityError("Yahoo Finance returned duplicate session dates.")
        expected = tuple(nyse_sessions(request.start, request.end))
        if tuple(days) != expected:
            missing = sorted(set(expected) - set(days))
            unexpected = sorted(set(days) - set(expected))
            sample = ", ".join(day.isoformat() for day in missing[:5])
            raise DataQualityError(
                f"Yahoo Finance data is incomplete for the requested NYSE range "
                f"(missing={len(missing)}, unexpected={len(unexpected)}; examples={sample})."
            )

        bars = tuple(
            MarketBar(session=day, close=Decimal(str(row["close"])))
            for day, row in zip(days, normalized)
        )
        canonical = "\n".join(
            f"{request.symbol},{bar.session.isoformat()},{format(bar.close, 'f')}"
            for bar in bars
        ).encode("utf-8")
        provenance = DataProvenance(
            provider="yfinance",
            retrieved_at=datetime.now(timezone.utc),
            requested_start=request.start,
            requested_end=request.end,
            symbol=request.symbol,
            currency="USD",
            adjusted=True,
            row_count=len(bars),
            sha256=sha256(canonical).hexdigest(),
        )
        return MarketHistory(request.symbol, bars, provenance)
