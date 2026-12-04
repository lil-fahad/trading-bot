"""Environment configuration. Alerts stay off unless ALERTS_ENABLED is true."""
from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .errors import AlertConfigError

_SYMBOL = re.compile(r"[A-Z][A-Z0-9.-]{0,14}")
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_MAX_SYMBOLS = 20


def normalize_symbol(symbol: str) -> str:
    text = str(symbol).strip().upper()
    if not _SYMBOL.fullmatch(text):
        raise AlertConfigError("Watchlist symbols must be US tickers such as AAPL, MSFT, or NVDA.")
    return text


def _flag(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    value = str(raw).strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise AlertConfigError(f"{name} must be true or false.")


def _number(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = float(str(raw).strip())
    except ValueError:
        raise AlertConfigError(f"{name} must be a finite number.") from None
    if not math.isfinite(value):
        raise AlertConfigError(f"{name} must be a finite number.")
    return value


def _integer(env: Mapping[str, str], name: str, default: int) -> int:
    value = _number(env, name, float(default))
    if int(value) != value:
        raise AlertConfigError(f"{name} must be an integer.")
    return int(value)


def parse_owner_chat_id(raw: object) -> int:
    text = "" if raw is None else str(raw).strip()
    if not text:
        raise AlertConfigError("TELEGRAM_OWNER_CHAT_ID is required.")
    try:
        owner = int(text)
    except ValueError:
        raise AlertConfigError("TELEGRAM_OWNER_CHAT_ID must be a positive integer.") from None
    if owner <= 0 or owner >= 2**53:
        raise AlertConfigError("TELEGRAM_OWNER_CHAT_ID must be a positive integer.")
    return owner


def _optional_owner(env: Mapping[str, str]) -> int | None:
    raw = env.get("TELEGRAM_OWNER_CHAT_ID")
    if raw is None or str(raw).strip() == "":
        return None
    return parse_owner_chat_id(raw)


def _watchlist(raw: object) -> tuple[str, ...]:
    text = "" if raw is None else str(raw).strip()
    if not text:
        return ()
    symbols = tuple(dict.fromkeys(normalize_symbol(part) for part in text.split(",") if part.strip()))
    if len(symbols) > _MAX_SYMBOLS:
        raise AlertConfigError("ALERTS_WATCHLIST accepts at most 20 symbols.")
    return symbols


@dataclass(frozen=True)
class Thresholds:
    buy_return: float = 0.01
    sell_return: float = 0.01
    min_confidence: float = 0.70
    low_quantile: float = 0.10
    high_quantile: float = 0.90

    def __post_init__(self) -> None:
        for name, value in (("buy_return", self.buy_return), ("sell_return", self.sell_return)):
            if not math.isfinite(value) or value < 0:
                raise AlertConfigError(f"{name} must be a finite threshold of at least 0.")
        if not math.isfinite(self.min_confidence) or not 0.0 <= self.min_confidence <= 1.0:
            raise AlertConfigError("min_confidence must be between 0 and 1.")
        if not (0.0 < self.low_quantile < self.high_quantile < 1.0):
            raise AlertConfigError("Quantile levels must satisfy 0 < low < high < 1.")


@dataclass(frozen=True)
class AlertSettings:
    enabled: bool = False
    watchlist: tuple[str, ...] = ()
    horizon: int = 5
    interval_seconds: int = 300
    buy_return_threshold: float = 0.01
    sell_return_threshold: float = 0.01
    min_confidence: float = 0.70
    cooldown_seconds: float = 3600
    low_quantile: float = 0.10
    high_quantile: float = 0.90
    price_csv_dir: Path | None = None
    nyse_hours_only: bool = True
    owner_chat_id: int | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise AlertConfigError("ALERTS_ENABLED must be true or false.")
        if not isinstance(self.watchlist, tuple) or len(self.watchlist) > _MAX_SYMBOLS:
            raise AlertConfigError("ALERTS_WATCHLIST accepts at most 20 symbols.")
        normalized = tuple(dict.fromkeys(normalize_symbol(symbol) for symbol in self.watchlist))
        if normalized != self.watchlist:
            object.__setattr__(self, "watchlist", normalized)
        if type(self.horizon) is not int or not 1 <= self.horizon <= 512:
            raise AlertConfigError("ALERTS_HORIZON must be an integer from 1 to 512.")
        if type(self.interval_seconds) is not int or not 1 <= self.interval_seconds <= 86400:
            raise AlertConfigError("ALERTS_INTERVAL_SECONDS must be an integer from 1 to 86400.")
        self.thresholds()
        if not math.isfinite(self.cooldown_seconds) or not 0 <= self.cooldown_seconds <= 7 * 86400:
            raise AlertConfigError("ALERTS_COOLDOWN_SECONDS must be between 0 and 7 days.")
        if self.price_csv_dir is not None and not isinstance(self.price_csv_dir, Path):
            raise AlertConfigError("ALERTS_PRICE_CSV_DIR must be a filesystem path.")
        if type(self.nyse_hours_only) is not bool:
            raise AlertConfigError("ALERTS_NYSE_HOURS_ONLY must be true or false.")
        if self.owner_chat_id is not None:
            parse_owner_chat_id(self.owner_chat_id)

    def thresholds(self) -> Thresholds:
        return Thresholds(
            buy_return=self.buy_return_threshold,
            sell_return=self.sell_return_threshold,
            min_confidence=self.min_confidence,
            low_quantile=self.low_quantile,
            high_quantile=self.high_quantile,
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "AlertSettings":
        source = os.environ if env is None else env
        enabled = _flag(source, "ALERTS_ENABLED", False)
        owner = _optional_owner(source)
        if enabled and owner is None:
            raise AlertConfigError("TELEGRAM_OWNER_CHAT_ID is required when alerts are enabled.")
        csv_raw = str(source.get("ALERTS_PRICE_CSV_DIR", "")).strip()
        return cls(
            enabled=enabled,
            watchlist=_watchlist(source.get("ALERTS_WATCHLIST", "")),
            horizon=_integer(source, "ALERTS_HORIZON", 5),
            interval_seconds=_integer(source, "ALERTS_INTERVAL_SECONDS", 300),
            buy_return_threshold=_number(source, "ALERTS_BUY_RETURN_THRESHOLD", 0.01),
            sell_return_threshold=_number(source, "ALERTS_SELL_RETURN_THRESHOLD", 0.01),
            min_confidence=_number(source, "ALERTS_MIN_CONFIDENCE", 0.70),
            cooldown_seconds=_number(source, "ALERTS_COOLDOWN_SECONDS", 3600),
            low_quantile=_number(source, "ALERTS_LOW_QUANTILE", 0.10),
            high_quantile=_number(source, "ALERTS_HIGH_QUANTILE", 0.90),
            price_csv_dir=Path(csv_raw) if csv_raw else None,
            nyse_hours_only=_flag(source, "ALERTS_NYSE_HOURS_ONLY", True),
            owner_chat_id=owner,
        )
