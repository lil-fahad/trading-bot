"""Interval loop over a watchlist. Off unless ALERTS_ENABLED=true.

The loop asks a Forecaster for a median and quantiles, then may send one
owner-only Telegram message. It does not call a broker.
"""
from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone

from .config import AlertConfigError, AlertSettings
from .errors import AlertError, AlertSafetyError
from .logging import get_logger
from .messages import format_alert
from .prices import CsvPriceSource
from .protocol import Forecaster, coerce_forecast
from .sender import OwnerOnlySender
from .session import in_nyse_regular_session
from .signals import Signal, SignalEngine

logger = get_logger("forecast_alerts.scheduler")

_BROKER_MARKERS = (
    "alpaca",
    "broker",
    "ccxt",
    "ib_insync",
    "ibapi",
    "autotrading",
    "options_paper",
    "telegram_bridge.trading",
    "telegram_bridge.market",
    "orderrouter",
    "ordergateway",
    "orderclient",
    "placeorder",
)


class SymbolCooldown:
    """Per-symbol dedup window. A second candidate for the same symbol waits."""

    def __init__(self, seconds: float, clock: Callable[[], float] | None = None):
        if seconds < 0:
            raise AlertSafetyError("Cooldown must be zero or positive.")
        self.seconds = float(seconds)
        self._clock = clock or time.monotonic
        self._sent_at: dict[str, float] = {}

    def allow(self, symbol: str, now: float | None = None) -> bool:
        previous = self._sent_at.get(symbol)
        if previous is None:
            return True
        stamp = self._clock() if now is None else now
        return stamp - previous >= self.seconds

    def mark(self, symbol: str, now: float | None = None) -> None:
        self._sent_at[symbol] = self._clock() if now is None else now


def _brokerish(source: object) -> bool:
    label = f"{type(source).__module__}.{type(source).__qualname__}".casefold()
    return any(marker in label for marker in _BROKER_MARKERS)


def delivered(result: object) -> bool:
    if not isinstance(result, dict):
        return False
    status = result.get("status")
    if status in {"failed", "unknown"}:
        return False
    return result.get("message_id") is not None or status == "sent"


class AlertLoop:
    def __init__(self, settings: AlertSettings, forecaster: Forecaster, prices: object, sender: object,
                 *, engine: SignalEngine | None = None, clock: Callable[[], float] | None = None,
                 now: Callable[[], datetime] | None = None):
        self.settings = settings
        self.forecaster = forecaster
        self.prices = prices
        self.sender = sender
        self.engine = engine or SignalEngine(settings.thresholds())
        self.clock = clock or time.monotonic
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.cooldown = SymbolCooldown(settings.cooldown_seconds, self.clock)

    async def run_once(self) -> list[Signal]:
        if not self.settings.enabled:
            return []
        if self.settings.nyse_hours_only and not in_nyse_regular_session(self.now()):
            logger.info("NYSE regular session is closed (America/New_York). No signal alerts sent.")
            return []
        if _brokerish(self.prices):
            raise AlertSafetyError("Price source looks like a broker adapter and is refused.")
        if not getattr(self.forecaster, "enabled", True):
            logger.info("Forecaster is disabled. No signal alerts sent.")
            return []
        sent: list[Signal] = []
        now = self.clock()
        for symbol in self.settings.watchlist:
            try:
                signal = await self._candidate(symbol)
            except AssertionError:
                raise
            except (AlertError, ValueError) as exc:
                logger.warning("Skipped %s (%s).", symbol, type(exc).__name__)
                continue
            if signal is None or not self.cooldown.allow(symbol, now):
                continue
            try:
                result = await self.sender.send(format_alert(signal))  # type: ignore[attr-defined]
            except AssertionError:
                raise
            except Exception as exc:
                logger.warning("Delivery skipped for %s (%s).", symbol, type(exc).__name__)
                continue
            if not delivered(result):
                logger.warning("Delivery skipped for %s (%s).", symbol, "undelivered")
                continue
            self.cooldown.mark(symbol, now)
            logger.info("Signal candidate %s %s horizon %s.", signal.symbol, signal.side, signal.horizon)
            sent.append(signal)
        return sent

    async def _candidate(self, symbol: str) -> Signal | None:
        raw = self.prices.prices(symbol)  # type: ignore[attr-defined]
        if inspect.isawaitable(raw):
            raw = await raw
        prices: Sequence[float] = tuple(raw)
        forecast = self.forecaster.forecast(prices, self.settings.horizon)
        if inspect.isawaitable(forecast):
            forecast = await forecast
        return self.engine.evaluate(symbol, prices, coerce_forecast(forecast), horizon=self.settings.horizon)

    async def run(self, stop: asyncio.Event | None = None) -> None:
        if not self.settings.enabled:
            logger.info("Forecast signal alerts are off.")
            return
        stop = stop or asyncio.Event()
        while not stop.is_set():
            await self.run_once()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.settings.interval_seconds)
            except TimeoutError:
                continue


def build_loop(settings: AlertSettings, env: Mapping[str, str] | None = None, *,
               forecaster: Forecaster | None = None, prices: object | None = None,
               sender: OwnerOnlySender | None = None, clock: Callable[[], float] | None = None,
               now: Callable[[], datetime] | None = None) -> AlertLoop:
    if prices is None:
        if settings.price_csv_dir is None:
            raise AlertConfigError("ALERTS_PRICE_CSV_DIR is required. Prices come from local CSV files.")
        prices = CsvPriceSource(settings.price_csv_dir)
    if sender is None:
        if env is None:
            raise AlertConfigError("TELEGRAM_BOT_TOKEN is invalid.")
        from .sender import owner_sender_from_env
        sender = owner_sender_from_env(env)
    if forecaster is None:
        from .chronos import ChronosAdapter
        forecaster = ChronosAdapter()
    return AlertLoop(settings, forecaster, prices, sender, clock=clock, now=now)
