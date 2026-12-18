"""Offline tests for forecast signal alerts. Telegram and the forecaster are mocked."""
from __future__ import annotations

import ast
import asyncio
import csv
import logging
import re
import subprocess
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from forecast_alerts import MODULE_TITLE
from forecast_alerts.chronos import ChronosAdapter
from forecast_alerts.config import AlertSettings
from forecast_alerts.errors import AlertConfigError, AlertSafetyError, ForecasterDisabled, SignalInputError
from forecast_alerts.logging import get_logger
from forecast_alerts.messages import DISCLAIMER_AR, DISCLAIMER_EN, format_alert
from forecast_alerts.prices import CsvPriceSource
from forecast_alerts.protocol import Forecast
from forecast_alerts.scheduler import AlertLoop, build_loop
from forecast_alerts.session import NYSE, in_nyse_regular_session
from forecast_alerts.sender import OwnerOnlySender, owner_sender_from_env
from forecast_alerts.signals import SignalEngine
from forecast_alerts.__main__ import main

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "forecast_alerts"
TOKEN = "123456789:AAEeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
NYSE_OPEN = datetime(2026, 12, 7, 15, 0, tzinfo=NYSE)

ORDER_CALLS = {
    "place_order", "submit_order", "create_order", "new_order", "post_order",
    "cancel_order", "replace_order", "get_order", "list_orders", "all_orders",
    "submit_trade", "execute_order", "route_order", "send_order", "close_order",
    "buy_order", "sell_order", "market_order", "limit_order", "place_trade",
}
FORBIDDEN_IMPORT_ROOTS = {
    "alpaca", "alpaca_trade_api", "ccxt", "ib_insync", "ibapi",
    "httpx", "requests", "aiohttp", "urllib", "socket", "subprocess", "websocket",
}
FORBIDDEN_IMPORT_MODULES = {
    "telegram_bridge.trading",
    "telegram_bridge.autotrading",
    "telegram_bridge.options_paper",
    "telegram_bridge.market",
}
ALLOWED_DYNAMIC_IMPORTS = {
    "chronos",
    "chronos_bolt",
    "telegram_bridge.chronos_bolt",
    "chronos_forecast",
}
BANNED_TEXT = (
    "AlpacaAPI",
    "TradingService",
    "submit_order",
    "place_order",
    "create_order",
    "paper-api.alpaca",
    "api.alpaca.markets",
    "/v2/orders",
    "APCA-API",
    "buy_order",
    "sell_order",
)


class Clock:
    def __init__(self, start: float = 0.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


class Feed:
    def __init__(self, series: dict[str, list[float]]):
        self.series = series
        self.calls: list[str] = []

    def prices(self, symbol: str) -> list[float]:
        self.calls.append(symbol)
        return list(self.series[symbol])


class Model:
    enabled = True

    def __init__(self, by_symbol: dict[str, Forecast]):
        self.by_symbol = by_symbol
        self.calls: list[str] = []

    def forecast(self, prices: list[float], horizon: int) -> Forecast:
        symbol = next(name for name, series in _ACTIVE.items() if list(series) == list(prices))
        self.calls.append(symbol)
        return self.by_symbol[symbol]


_ACTIVE: dict[str, list[float]] = {}


class RecordingSender:
    def __init__(self):
        self.payloads: list[str] = []

    async def send(self, text: str, **extra: object) -> dict:
        if extra:
            raise AssertionError(extra)
        self.payloads.append(text)
        return {"status": "sent", "message_id": len(self.payloads)}


class FakeAPI:
    def __init__(self):
        self.calls: list[dict] = []

    async def call(self, method: str, **parameters: object) -> dict:
        self.calls.append({"method": method, **parameters})
        return {"message_id": len(self.calls)}


def _open_loop(*args, **kwargs) -> AlertLoop:
    kwargs.setdefault("now", lambda: NYSE_OPEN)
    return AlertLoop(*args, **kwargs)


def _settings(**overrides: object) -> AlertSettings:
    values = dict(
        enabled=True,
        watchlist=("AAPL",),
        horizon=5,
        interval_seconds=60,
        cooldown_seconds=100,
        owner_chat_id=111,
    )
    values.update(overrides)
    return AlertSettings(**values)


def _forecast(median: float, low: float, high: float, confidence: float | None) -> Forecast:
    return Forecast(median=median, quantiles={0.1: low, 0.5: median, 0.9: high}, confidence=confidence)


def test_module_title():
    assert MODULE_TITLE == "Forecast Signal Alerts"


@pytest.mark.parametrize(
    ("median", "low", "high", "confidence", "expected"),
    [
        (102.0, 101.0, 104.0, 0.0, "BUY"),
        (102.0, 99.0, 104.0, 0.9, "BUY"),
        (102.0, 99.0, 104.0, 0.7, "BUY"),
        (102.0, 99.0, 104.0, 0.69, None),
        (102.0, 100.0, 104.0, 0.0, None),
        (102.0, 99.0, 104.0, None, None),
        (98.0, 96.0, 99.0, 0.0, "SELL"),
        (98.0, 96.0, 101.0, 0.9, "SELL"),
        (98.0, 96.0, 101.0, 0.2, None),
        (100.2, 100.1, 100.4, 0.99, None),
    ],
)
def test_signal_thresholds(median, low, high, confidence, expected):
    signal = SignalEngine().evaluate(
        "AAPL", [100.0, 100.0], _forecast(median, low, high, confidence), horizon=5,
    )
    if expected is None:
        assert signal is None
    else:
        assert signal is not None
        assert signal.side == expected
        assert signal.symbol == "AAPL"
        assert signal.horizon == 5
        assert signal.last_price == 100.0


def test_return_equal_to_threshold_is_not_a_signal():
    last = 100.0
    buy_median = 101.0
    buy_return = buy_median / last - 1.0
    engine = SignalEngine()
    engine.thresholds = type(engine.thresholds)(
        buy_return=buy_return,
        sell_return=0.01,
        min_confidence=0.70,
        low_quantile=0.10,
        high_quantile=0.90,
    )
    assert engine.evaluate("AAPL", [last, last], _forecast(buy_median, 100.5, 102.0, 0.99), horizon=5) is None

    sell_median = 99.0
    sell_return = -(sell_median / last - 1.0)
    engine.thresholds = type(engine.thresholds)(
        buy_return=0.01,
        sell_return=sell_return,
        min_confidence=0.70,
        low_quantile=0.10,
        high_quantile=0.90,
    )
    assert engine.evaluate("AAPL", [last, last], _forecast(sell_median, 98.0, 99.5, 0.99), horizon=5) is None


def test_contradictory_rules_abstain():
    from forecast_alerts.config import Thresholds
    engine = SignalEngine()
    raw = Thresholds.__new__(Thresholds)
    object.__setattr__(raw, "buy_return", -1.0)
    object.__setattr__(raw, "sell_return", -1.0)
    object.__setattr__(raw, "min_confidence", 0.70)
    object.__setattr__(raw, "low_quantile", 0.10)
    object.__setattr__(raw, "high_quantile", 0.90)
    engine.thresholds = raw
    assert engine.evaluate("AAPL", [100.0, 100.0], _forecast(102.0, 101.0, 104.0, 1.0), horizon=5) is None


def test_cooldown_and_dedup_per_symbol():
    series = {"AAPL": [100.0, 100.0, 100.0], "MSFT": [50.0, 50.0, 50.0]}
    global _ACTIVE
    _ACTIVE = series
    feed = Feed(series)
    bullish = {
        "AAPL": _forecast(103.0, 101.0, 106.0, 0.2),
        "MSFT": _forecast(52.0, 51.0, 54.0, 0.2),
    }
    bearish = {
        "AAPL": _forecast(97.0, 95.0, 99.0, 0.2),
        "MSFT": _forecast(52.0, 51.0, 54.0, 0.2),
    }
    model = Model(bullish)
    sender = RecordingSender()
    clock = Clock(0.0)
    loop = _open_loop(
        _settings(watchlist=("AAPL", "MSFT"), cooldown_seconds=100),
        model, feed, sender, clock=clock,
    )

    first = asyncio.run(loop.run_once())
    assert [item.symbol for item in first] == ["AAPL", "MSFT"]
    assert len(sender.payloads) == 2

    model.by_symbol = bearish
    second = asyncio.run(loop.run_once())
    assert second == []
    assert len(sender.payloads) == 2

    clock.now = 100.0
    third = asyncio.run(loop.run_once())
    assert [item.side for item in third] == ["SELL", "BUY"]
    assert len(sender.payloads) == 4


def test_owner_only_delivery(monkeypatch):
    created: dict[str, FakeTokenAPI] = {}

    class FakeTokenAPI:
        def __init__(self, token: str, client: object = None):
            if not re.fullmatch(r"[0-9]{5,16}:[A-Za-z0-9_-]{30,80}", token):
                raise AssertionError("token shape")
            self.calls: list[dict] = []

        async def call(self, method: str, **parameters: object) -> dict:
            self.calls.append({"method": method, **parameters})
            return {"message_id": 7}

    package = types.ModuleType("telegram_bridge")
    package.__path__ = []  # type: ignore[attr-defined]
    telegram = types.ModuleType("telegram_bridge.telegram")
    telegram.TelegramAPI = FakeTokenAPI
    monkeypatch.setitem(sys.modules, "telegram_bridge", package)
    monkeypatch.setitem(sys.modules, "telegram_bridge.telegram", telegram)

    sender = owner_sender_from_env({
        "TELEGRAM_OWNER_CHAT_ID": "424242",
        "TELEGRAM_BOT_TOKEN": TOKEN,
    })
    created["sender_api"] = sender._api
    result = asyncio.run(sender.send("إشارة مرشحة: شراء"))
    assert result["message_id"] == 7
    call = sender._api.calls[0]
    assert call["method"] == "sendMessage"
    assert call["chat_id"] == 424242
    assert DISCLAIMER_AR in call["text"]
    assert DISCLAIMER_EN in call["text"]
    assert TOKEN not in repr(call)
    assert TOKEN not in repr(sender)
    assert "424242" not in repr(sender)

    with pytest.raises(AlertSafetyError):
        asyncio.run(sender.send("hello", chat_id=999))
    assert len(sender._api.calls) == 1

    source = (PACKAGE / "sender.py").read_text(encoding="utf-8")
    assert "TelegramAPI" in source
    assert "sendMessage" in source

    api = FakeAPI()
    direct = OwnerOnlySender(424242, api)
    series = {"AAPL": [100.0, 100.0]}
    loop = _open_loop(
        _settings(owner_chat_id=111),
        Model({"AAPL": _forecast(103.0, 101.0, 106.0, 0.1)}),
        Feed(series),
        direct,
        clock=Clock(),
    )
    global _ACTIVE
    _ACTIVE = series
    sent = asyncio.run(loop.run_once())
    assert len(sent) == 1
    assert api.calls[0]["chat_id"] == 424242
    assert api.calls[0]["chat_id"] != 111
    assert DISCLAIMER_EN in api.calls[0]["text"]


def test_disabled_by_default():
    assert AlertSettings().enabled is False
    assert AlertSettings.from_env({}).enabled is False
    assert AlertSettings.from_env({"ALERTS_ENABLED": "false"}).enabled is False
    with pytest.raises(AlertConfigError):
        AlertSettings.from_env({"ALERTS_ENABLED": "true"})

    class Boom:
        enabled = True

        def forecast(self, prices, horizon):
            raise AssertionError("forecaster called while disabled")

        def prices(self, symbol):
            raise AssertionError("prices called while disabled")

    sender = RecordingSender()
    settings = AlertSettings.from_env({})
    loop = AlertLoop(settings, Boom(), Boom(), sender)
    assert asyncio.run(loop.run_once()) == []
    assert asyncio.run(loop.run()) is None
    assert sender.payloads == []

    assert main({}) == 0


def test_disabled_forecaster_sends_nothing(capsys):
    adapter = ChronosAdapter(("forecast_alerts_missing_chronos_xyz",), probe_pipeline=False)
    assert adapter.enabled is False
    with pytest.raises(ForecasterDisabled):
        adapter.forecast([100.0, 101.0], 5)

    class BoomFeed:
        def prices(self, symbol):
            raise AssertionError("prices called while forecaster disabled")

    sender = RecordingSender()
    loop = _open_loop(_settings(), adapter, BoomFeed(), sender)
    assert asyncio.run(loop.run_once()) == []
    assert sender.payloads == []

    class Disabled:
        def __init__(self, *args, **kwargs):
            self.enabled = False

    import forecast_alerts.__main__ as entry
    original = entry.ChronosAdapter
    entry.ChronosAdapter = Disabled
    modules_before = set(sys.modules)
    try:
        assert main({"ALERTS_ENABLED": "true", "TELEGRAM_OWNER_CHAT_ID": "5", "ALERTS_WATCHLIST": "AAPL"}) == 0
    finally:
        entry.ChronosAdapter = original
    assert "No messages sent." in capsys.readouterr().out
    banned = [
        name
        for name in sys.modules
        if name not in modules_before
        and (
            name == "alpaca"
            or name.startswith("alpaca.")
            or name.startswith("telegram_bridge.trading")
            or name.startswith("ccxt")
        )
    ]
    assert banned == []


def test_chronos_adapter_uses_importable_module(monkeypatch):
    function_mod = types.ModuleType("chronos_bolt_fn")

    def forecast(prices, horizon):
        last = float(prices[-1])
        return {"median": last + horizon, "quantiles": {0.1: last, 0.5: last + horizon, 0.9: last + 2 * horizon}}

    function_mod.forecast = forecast
    monkeypatch.setitem(sys.modules, "chronos_bolt_fn", function_mod)
    adapter = ChronosAdapter(("chronos_bolt_fn",), probe_pipeline=False)
    assert adapter.enabled is True
    result = adapter.forecast([10.0, 11.0], 4)
    assert result.median == 15.0
    assert result.quantiles[0.9] == 19.0

    class_mod = types.ModuleType("chronos_bolt_cls")

    class ChronosBoltForecaster:
        def forecast(self, prices, horizon):
            last = float(prices[-1])
            return (last * 1.1, {0.1: last * 1.01, 0.5: last * 1.1, 0.9: last * 1.2}, 0.4)

    class_mod.ChronosBoltForecaster = ChronosBoltForecaster
    monkeypatch.setitem(sys.modules, "chronos_bolt_cls", class_mod)
    class_adapter = ChronosAdapter(("chronos_bolt_cls",), probe_pipeline=False)
    produced = class_adapter.forecast([100.0, 100.0], 5)
    assert produced.median == pytest.approx(110.0)
    assert produced.confidence == pytest.approx(0.4)
    assert produced.quantiles[0.1] == pytest.approx(101.0)


def test_chronos_bolt_pipeline_uses_keyword_context(monkeypatch):
    import forecast_alerts.chronos as chronos_module

    class Row:
        def tolist(self):
            return [101.0, 102.0, 103.0]

    class Tensor:
        ndim = 3

        def detach(self):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def __getitem__(self, key):
            assert key == (0, -1)
            return Row()

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.tensor = lambda values, dtype: ("tensor", list(values), dtype)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class Pipeline:
        def predict_quantiles(self, *, context, prediction_length, quantile_levels):
            assert context == ("tensor", [100.0, 101.0], "float32")
            assert prediction_length == 2
            assert quantile_levels == [0.1, 0.5, 0.9]
            return Tensor()

    result = chronos_module._forecast_with_pipeline(Pipeline(), [100.0, 101.0], 2)
    assert result.median == 102.0
    assert result.quantiles == {0.1: 101.0, 0.5: 102.0, 0.9: 103.0}


def test_arabic_message_has_required_fields():
    signal = SignalEngine().evaluate(
        "AAPL", [100.0, 100.0], _forecast(102.0, 101.0, 104.0, 0.2), horizon=5,
    )
    assert signal is not None and signal.side == "BUY"
    text = format_alert(signal)
    assert "إشارة مرشحة: شراء" in text
    assert "الرمز: AAPL" in text
    assert "الأفق: 5 خطوة" in text
    assert "الحركة المتوقعة: +2.00%" in text
    assert "النطاق: 101.00 – 104.00 USD" in text
    assert "USD" in text
    assert "NYSE" in text
    assert "America/New_York" in text
    assert DISCLAIMER_AR in text
    assert DISCLAIMER_EN in text
    assert not any(line.startswith("/") for line in text.splitlines())

    sell = SignalEngine().evaluate(
        "MSFT", [50.0, 50.0], _forecast(48.0, 47.0, 49.0, 0.1), horizon=3,
    )
    assert sell is not None and sell.side == "SELL"
    sell_text = format_alert(sell)
    assert "إشارة مرشحة: بيع" in sell_text
    assert "الرمز: MSFT" in sell_text
    assert "الأفق: 3 خطوة" in sell_text
    assert "الحركة المتوقعة: -4.00%" in sell_text
    assert DISCLAIMER_EN in sell_text


def test_local_csv_prices_and_loop(tmp_path: Path):
    path = tmp_path / "AAPL.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "close"])
        writer.writeheader()
        writer.writerow({"date": "2024-01-02", "close": "100"})
        writer.writerow({"date": "2024-01-03", "close": "100"})
    source = CsvPriceSource(tmp_path)
    assert source.prices("aapl") == [100.0, 100.0]
    sender = RecordingSender()
    loop = _open_loop(
        _settings(price_csv_dir=tmp_path),
        Model({"AAPL": _forecast(103.0, 101.0, 105.0, 0.0)}),
        source,
        sender,
        clock=Clock(),
    )
    global _ACTIVE
    _ACTIVE = {"AAPL": [100.0, 100.0]}
    sent = asyncio.run(loop.run_once())
    assert [item.side for item in sent] == ["BUY"]
    assert "AAPL" in sender.payloads[0]


@pytest.mark.parametrize("bad_close", ["0", "-1", "nan", "inf"])
def test_local_csv_rejects_invalid_close(tmp_path: Path, bad_close: str):
    path = tmp_path / "AAPL.csv"
    path.write_text(
        "date,close\n2024-01-02,100\n2024-01-03," + bad_close + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SignalInputError, match="invalid close"):
        CsvPriceSource(tmp_path).prices("AAPL")


def test_broker_price_source_is_refused():
    class AlpacaData:
        def prices(self, symbol):
            raise AssertionError("broker feed was called")

    sender = RecordingSender()
    loop = _open_loop(_settings(), Model({}), AlpacaData(), sender)
    with pytest.raises(AlertSafetyError):
        asyncio.run(loop.run_once())
    assert sender.payloads == []


def test_us_tickers_and_nyse_hours():
    from forecast_alerts.config import normalize_symbol
    assert normalize_symbol("nvda") == "NVDA"
    assert AlertSettings.from_env({"ALERTS_WATCHLIST": "aapl, MSFT, nvda"}).watchlist == ("AAPL", "MSFT", "NVDA")
    assert AlertSettings.from_env({}).nyse_hours_only is True
    for symbol in ("2222.SR", "1120.SR", "1A"):
        with pytest.raises(AlertConfigError):
            normalize_symbol(symbol)

    closed = datetime(2026, 12, 5, 15, 0, tzinfo=ZoneInfo("America/New_York"))
    assert in_nyse_regular_session(datetime(2026, 12, 7, 9, 30, tzinfo=NYSE)) is True
    assert in_nyse_regular_session(datetime(2026, 12, 7, 15, 59, tzinfo=NYSE)) is True
    assert in_nyse_regular_session(datetime(2026, 12, 7, 20, 0, tzinfo=timezone.utc)) is True
    assert in_nyse_regular_session(datetime(2026, 12, 7, 16, 0, tzinfo=NYSE)) is False
    assert in_nyse_regular_session(datetime(2026, 12, 7, 9, 29, tzinfo=NYSE)) is False
    assert in_nyse_regular_session(closed) is False
    assert in_nyse_regular_session(datetime(2026, 12, 6, 12, 0, tzinfo=NYSE)) is False

    series = {"NVDA": [100.0, 100.0]}
    global _ACTIVE
    _ACTIVE = series
    sender = RecordingSender()
    feed = Feed(series)
    loop = AlertLoop(
        _settings(watchlist=("NVDA",)),
        Model({"NVDA": _forecast(110.0, 105.0, 115.0, 0.95)}),
        feed,
        sender,
        now=lambda: closed,
    )
    assert asyncio.run(loop.run_once()) == []
    assert sender.payloads == []
    assert feed.calls == []

    loop.now = lambda: NYSE_OPEN
    sent = asyncio.run(loop.run_once())
    assert [item.symbol for item in sent] == ["NVDA"]
    assert "USD" in sender.payloads[0]
    assert "NYSE" in sender.payloads[0]

    weekend = AlertLoop(
        _settings(watchlist=("NVDA",), nyse_hours_only=False),
        Model({"NVDA": _forecast(110.0, 105.0, 115.0, 0.95)}),
        Feed(series),
        RecordingSender(),
        now=lambda: closed,
    )
    assert [item.symbol for item in asyncio.run(weekend.run_once())] == ["NVDA"]

    with pytest.raises(AlertConfigError, match="ALERTS_PRICE_CSV_DIR"):
        build_loop(_settings(price_csv_dir=None), {})


def test_logs_redact_bot_tokens(caplog):
    caplog.set_level(logging.INFO, logger="forecast_alerts.scheduler")
    get_logger("forecast_alerts.scheduler").info("delivery failed %s", TOKEN)
    assert TOKEN not in caplog.text
    assert "[redacted]" in caplog.text


def test_import_does_not_load_broker_modules():
    script = (
        "import sys\n"
        "import forecast_alerts  # noqa: F401\n"
        "banned = [n for n in sys.modules if n == 'alpaca' or n.startswith('alpaca.')"
        " or n.startswith('telegram_bridge.trading') or n.startswith('ccxt')]\n"
        "assert banned == [], banned\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def _module_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _module_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _scan(path: Path, tree: ast.AST) -> list[str]:
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in FORBIDDEN_IMPORT_ROOTS or alias.name in FORBIDDEN_IMPORT_MODULES:
                    violations.append(f"{path.name}:{node.lineno} import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".", 1)[0]
            if root in FORBIDDEN_IMPORT_ROOTS or module in FORBIDDEN_IMPORT_MODULES:
                violations.append(f"{path.name}:{node.lineno} from {module}")
            if module.startswith("telegram_bridge") and module not in {"telegram_bridge.telegram", "telegram_bridge.chronos_bolt"}:
                violations.append(f"{path.name}:{node.lineno} from {module}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in ORDER_CALLS:
            violations.append(f"{path.name}:{node.lineno} def {node.name}")
        elif isinstance(node, ast.Attribute) and node.attr in ORDER_CALLS:
            violations.append(f"{path.name}:{node.lineno} .{node.attr}")
        elif isinstance(node, ast.Name) and node.id in ORDER_CALLS:
            violations.append(f"{path.name}:{node.lineno} {node.id}")
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            if name in {"eval", "exec", "__import__", "system", "popen"}:
                violations.append(f"{path.name}:{node.lineno} call {name}")
            if isinstance(func, ast.Attribute) and func.attr == "call":
                if not node.args or not isinstance(node.args[0], ast.Constant) or node.args[0].value != "sendMessage":
                    violations.append(f"{path.name}:{node.lineno} telegram method is not sendMessage")
            if isinstance(func, ast.Attribute) and func.attr == "import_module" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value not in ALLOWED_DYNAMIC_IMPORTS:
                    violations.append(f"{path.name}:{node.lineno} import_module {arg.value}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for banned in BANNED_TEXT:
                if banned in node.value:
                    violations.append(f"{path.name}:{node.lineno} text {banned}")
    return violations


def test_no_broker_or_order_calls():
    violations: list[str] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations.extend(_scan(path, tree))
        text = path.read_text(encoding="utf-8")
        for banned in BANNED_TEXT:
            if banned in text:
                violations.append(f"{path.name} source contains {banned}")
    assert violations == []
