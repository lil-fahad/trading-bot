"""Small immutable domain contracts; standard-library imports only."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import re
from typing import Mapping
from uuid import uuid4

from .errors import DataQualityError, QuantStackError

_SYMBOL = re.compile(r"[A-Z][A-Z0-9.]{0,9}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _decimal(value: object, label: str) -> Decimal:
    if isinstance(value, (float, bool)):
        raise DataQualityError(f"{label} must be a decimal string or integer.")
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise DataQualityError(f"{label} must be a finite decimal.") from None
    if not result.is_finite():
        raise DataQualityError(f"{label} must be finite.")
    return result


def _symbol(value: str) -> str:
    normalized = str(value).strip().upper()
    if not _SYMBOL.fullmatch(normalized):
        raise DataQualityError("Use a supported US ticker symbol.")
    return normalized


@dataclass(frozen=True)
class MarketBar:
    session: date
    close: Decimal

    def __post_init__(self) -> None:
        if isinstance(self.session, datetime) or not isinstance(self.session, date):
            raise DataQualityError("MarketBar.session must be a date, not a timestamp.")
        close = _decimal(self.close, "close")
        if close <= 0:
            raise DataQualityError("Market prices must be positive.")
        object.__setattr__(self, "close", close)


@dataclass(frozen=True)
class DataProvenance:
    provider: str
    retrieved_at: datetime
    requested_start: date
    requested_end: date
    symbol: str
    currency: str
    adjusted: bool
    row_count: int
    sha256: str

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise DataQualityError("Data provider provenance is required.")
        if self.retrieved_at.tzinfo is None or self.retrieved_at.utcoffset() is None:
            raise DataQualityError("retrieved_at must be timezone-aware.")
        if self.requested_start > self.requested_end:
            raise DataQualityError("The requested data range is inverted.")
        if _symbol(self.symbol) != self.symbol:
            raise DataQualityError("Provenance symbol must be normalized.")
        if self.currency != "USD":
            raise DataQualityError("Only USD market data is supported.")
        if not isinstance(self.adjusted, bool):
            raise DataQualityError("The adjustment policy must be explicit.")
        if isinstance(self.row_count, bool) or not isinstance(self.row_count, int) or self.row_count < 1:
            raise DataQualityError("Provenance row_count must be a positive integer.")
        if not _SHA256.fullmatch(self.sha256):
            raise DataQualityError("A normalized input SHA-256 hash is required.")


@dataclass(frozen=True)
class MarketHistory:
    symbol: str
    bars: tuple[MarketBar, ...]
    provenance: DataProvenance

    def __post_init__(self) -> None:
        normalized = _symbol(self.symbol)
        if normalized != self.symbol or self.provenance.symbol != normalized:
            raise DataQualityError("History and provenance symbols must match and be normalized.")
        if not self.bars:
            raise DataQualityError("Market history is empty.")
        if len(self.bars) != self.provenance.row_count:
            raise DataQualityError("Market history row count does not match provenance.")
        previous = None
        for bar in self.bars:
            if not isinstance(bar, MarketBar):
                raise DataQualityError("History must contain MarketBar values.")
            if previous is not None and bar.session <= previous:
                raise DataQualityError("Market sessions must be strictly increasing and unique.")
            if not self.provenance.requested_start <= bar.session <= self.provenance.requested_end:
                raise DataQualityError("A market row is outside the requested date range.")
            previous = bar.session


@dataclass(frozen=True)
class QuantRunRequest:
    symbol: str
    start: date
    end: date
    horizon: int = 5
    mode: str = "research"

    def __post_init__(self) -> None:
        normalized = _symbol(self.symbol)
        object.__setattr__(self, "symbol", normalized)
        if not isinstance(self.start, date) or isinstance(self.start, datetime):
            raise QuantStackError("start must be an ISO calendar date.")
        if not isinstance(self.end, date) or isinstance(self.end, datetime):
            raise QuantStackError("end must be an ISO calendar date.")
        if self.start > self.end:
            raise QuantStackError("start must be on or before end.")
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int) or not 1 <= self.horizon <= 64:
            raise QuantStackError("horizon must be an integer from 1 to 64.")
        if self.mode not in {"research", "paper"}:
            raise QuantStackError("mode must be research or paper; live execution is unsupported.")


@dataclass(frozen=True)
class ForecastOutput:
    model_id: str
    horizon: int
    direction: str
    expected_return: Decimal
    confidence: Decimal

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise QuantStackError("Forecast model id is required.")
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int) or self.horizon < 1:
            raise DataQualityError("Forecast horizon must be a positive integer.")
        if self.direction not in {"long", "short", "flat"}:
            raise QuantStackError("Forecast direction must be long, short, or flat.")
        expected = _decimal(self.expected_return, "expected_return")
        confidence = _decimal(self.confidence, "confidence")
        if not Decimal("0") <= confidence <= Decimal("1"):
            raise QuantStackError("Forecast confidence must be between 0 and 1.")
        if self.direction == "long" and expected <= 0:
            raise DataQualityError("Forecast direction long requires a positive expected_return.")
        if self.direction == "short" and expected >= 0:
            raise DataQualityError("Forecast direction short requires a negative expected_return.")
        object.__setattr__(self, "expected_return", expected)
        object.__setattr__(self, "confidence", confidence)


@dataclass(frozen=True)
class QuantRunResult:
    run_id: str
    request: QuantRunRequest
    provenance: DataProvenance
    forecast: ForecastOutput
    summary: Mapping[str, object] = field(default_factory=dict)

    @classmethod
    def create(cls, request, provenance, forecast, summary=None):
        return cls(str(uuid4()), request, provenance, forecast, dict(summary or {}))

    def as_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "symbol": self.request.symbol,
            "mode": self.request.mode,
            "horizon": self.request.horizon,
            "forecast": {
                "model_id": self.forecast.model_id,
                "direction": self.forecast.direction,
                "expected_return": str(self.forecast.expected_return),
                "confidence": str(self.forecast.confidence),
            },
            "provenance": {
                "provider": self.provenance.provider,
                "retrieved_at": self.provenance.retrieved_at.isoformat(),
                "requested_start": self.provenance.requested_start.isoformat(),
                "requested_end": self.provenance.requested_end.isoformat(),
                "currency": self.provenance.currency,
                "adjusted": self.provenance.adjusted,
                "row_count": self.provenance.row_count,
                "sha256": self.provenance.sha256,
            },
            "summary": dict(self.summary),
        }
