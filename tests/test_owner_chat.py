import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from telegram_bridge.ai_chat import (
    ChatWorker,
    _assistant_message,
    _tool_calls,
    classify_update,
    is_cancellation,
    is_confirmation,
)
from telegram_bridge.ai_settings import (
    AI_HTTP_TIMEOUT,
    DEFAULT_AI_BASE_URL,
    DEFAULT_AI_MODEL,
    MODEL_ERROR_REPLY,
    NOT_CONFIGURED_REPLY,
    ai_api_key_from_env,
)
from telegram_bridge.ai_tools import dispatch_tool, tool_specs
from telegram_bridge.config import Config, hash_password
from telegram_bridge.options_paper import OptionsPaperEngine
from telegram_bridge.railway_bootstrap import ensure_config_from_env
from telegram_bridge.storage import Store

TOKEN = "123456789:" + ("A" * 35)
OWNER = 111


def make_config(tmp_path, **overrides):
    raw = dict(
        bot_token=TOKEN,
        allowed_chat_ids=(OWNER,),
        password_hash=hash_password("pw"),
        public_base_url="http://127.0.0.1:8787",
        data_dir=tmp_path,
        owner_chat_id=OWNER,
        prediction_enabled=False,
        trading_enabled=False,
        ai_api_key="test-gemini-key",
        ai_base_url=DEFAULT_AI_BASE_URL,
        ai_model=DEFAULT_AI_MODEL,
    )
    raw.update(overrides)
    return Config(**raw)


def text_update(chat_id, text, update_id=1, command=False):
    message = {
        "message_id": update_id,
        "date": int(time.time()),
        "chat": {"id": chat_id, "type": "private", "first_name": "Fahad"},
        "from": {"id": chat_id, "is_bot": False},
        "text": text,
    }
    if command:
        message["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
    return {"update_id": update_id, "message": message}


class FakeFeed:
    async def snapshot(self, symbol):
        daily = [400 + i * 0.4 for i in range(40)]
        intra = [daily[-1] + i * 0.05 for i in range(30)]
        return {
            "symbol": symbol,
            "spot": 500.5,
            "closes_5m": intra,
            "daily_closes": daily,
            "timestamp": time.time(),
            "market_open": True,
            "headlines": [],
        }

    async def close(self):
        return None


class FakePredictions:
    def __init__(self):
        self.market = None
        self.calls = []

    async def predict(self, symbol, horizon=5):
        self.calls.append((symbol, horizon))
        return {
            "symbol": symbol,
            "horizon_sessions": horizon,
            "as_of": "2026-12-01",
            "last_close": 123.45,
            "signal": "up",
            "probability_up": 0.62,
            "forecast_price": 125.0,
            "forecast_return_pct": 1.25,
            "price_interval": [120.0, 130.0],
            "abstain_reasons": [],
            "stale": False,
            "warnings": [],
            "source": "test",
            "backtest": {"rows": [{"hidden": 1}], "n": 1},
        }


def bridge_for(tmp_path, **config_overrides):
    config = make_config(tmp_path, **config_overrides)
    store = Store(tmp_path / "bridge.sqlite3")
    bridge = SimpleNamespace(
        config=config,
        store=store,
        stop=__import__("asyncio").Event(),
        owner="tester",
        poll_error=None,
        last_poll_ok=time.time(),
        api=None,
        predictions=FakePredictions(),
    )
    bridge.options_paper = OptionsPaperEngine(bridge, feed=FakeFeed())
    return bridge


def test_defaults_and_key_alias():
    assert DEFAULT_AI_BASE_URL == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert DEFAULT_AI_MODEL == "gemini-flash-lite-latest"
    assert AI_HTTP_TIMEOUT == 30
    assert "/optionsstatus" in MODEL_ERROR_REPLY
    assert "الأوامر" in MODEL_ERROR_REPLY
    assert ai_api_key_from_env({"AI_API_KEY": "primary", "GEMINI_API_KEY": "alias"}) == "primary"
    assert ai_api_key_from_env({"GEMINI_API_KEY": "alias"}) == "alias"
    assert ai_api_key_from_env({"OTHER_API_KEY": "nope"}) == ""
    assert "aistudio.google.com/apikey" in NOT_CONFIGURED_REPLY


def test_command_versus_free_text_and_owner_filter():
    config = make_config(pathlib_tmp())
    assert classify_update(text_update(OWNER, "/optionsstatus", command=True), config) == "command"
    assert classify_update(text_update(OWNER, "كم ربح الورق؟"), config) == "chat"
    assert classify_update(text_update(222, "كم ربح الورق؟"), config) == "ignore"
    assert classify_update(text_update(222, "/optionsstatus", command=True), config) == "ignore"
    assert classify_update(text_update(OWNER, "/notacommand", command=True), config) == "ignore"
    forwarded = text_update(OWNER, "hello")
    forwarded["message"]["forward_date"] = int(time.time())
    assert classify_update(forwarded, config) == "ignore"


def pathlib_tmp():
    import tempfile
    from pathlib import Path
    return Path(tempfile.mkdtemp())


def test_echoed_tool_call_keeps_thought_signature():
    signature = {"google": {"thought_signature": "opaque-signature"}}
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "",
            "type": "function",
            "function": {"name": "get_quote", "arguments": "{\"symbol\":\"SPY\"}"},
            "extra_content": signature,
        }],
    }
    calls = _tool_calls(message)
    echoed = _assistant_message(message, calls)
    echoed_call = echoed["tool_calls"][0]
    assert echoed_call["id"] == "call_1"
    assert echoed_call["extra_content"] is signature
    assert echoed_call["extra_content"]["google"]["thought_signature"] == "opaque-signature"
    message["tool_calls"][0]["id"] = "gemini-call-9"
    echoed = _assistant_message(message, _tool_calls(message))
    assert echoed["tool_calls"][0]["id"] == "gemini-call-9"
    assert echoed["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "opaque-signature"


def test_confirmation_phrases():
    assert is_confirmation("نعم")
    assert is_confirmation("  YES. ")
    assert not is_confirmation("نعم اشتري عقد")
    assert is_cancellation("لا")
    assert is_cancellation("Cancel")
    assert not is_cancellation("لا أريد السعر فقط")


def test_bootstrap_uses_gemini_defaults(tmp_path):
    env = {
        "TELEGRAM_BOT_TOKEN": TOKEN,
        "TELEGRAM_OWNER_CHAT_ID": str(OWNER),
        "GEMINI_API_KEY": "alias-key",
    }
    config = ensure_config_from_env(tmp_path / "config.json", env)
    assert config.ai_api_key == "alias-key"
    assert config.ai_model == "gemini-flash-lite-latest"
    assert config.ai_base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
    env["AI_API_KEY"] = "primary-key"
    config = ensure_config_from_env(tmp_path / "config.json", env)
    assert config.ai_api_key == "primary-key"


def test_sahm_tools_are_optional(tmp_path):
    bare = bridge_for(tmp_path)
    names = [spec["function"]["name"] for spec in tool_specs(bare)]
    assert "sahm_quote" not in names
    assert "propose_paper_trade" in names
    configured = bridge_for(tmp_path / "b", sahm_api_url="https://sahm.example", sahm_api_key="sahm-test")
    names = [spec["function"]["name"] for spec in tool_specs(configured)]
    assert {"sahm_quote", "sahm_indicators", "sahm_signal", "sahm_forecast"} <= set(names)


def test_readonly_dispatch_and_confirmation_gate(tmp_path):
    bridge = bridge_for(tmp_path)

    async def run():
        unknown = json.loads(await dispatch_tool(bridge, "place_order", {"symbol": "SPY"}))
        assert unknown["error"] == "unknown_tool"
        assert unknown["executed"] is False
        quote = json.loads(await dispatch_tool(bridge, "get_quote", {"symbol": "SPY"}))
        assert quote["spot"] == 500.5
        assert quote["executed"] is False
        forecast = json.loads(await dispatch_tool(bridge, "predict_symbol", {"symbol": "SPY", "horizon_sessions": 5}))
        assert forecast["last_close"] == 123.45
        assert "rows" not in json.dumps(forecast)
        scan = json.loads(await dispatch_tool(bridge, "scan_rising", {"symbols": ["SPY"]}))
        assert scan["rows"][0]["spot"] == 500.5
        staged = json.loads(await dispatch_tool(bridge, "propose_paper_trade", {"symbol": "SPY", "option_type": "call"}))
        assert staged["executed"] is False
        assert staged["pending_confirmation"] is True
        assert staged["spot"] == 500.5
        assert bridge.store.db.execute("SELECT COUNT(*) FROM option_positions").fetchone()[0] == 0
        worker = ChatWorker(bridge)
        reply, markup = await worker.handle_text(OWNER, "نعم")
        assert "صفقة ورقية فقط" in reply
        assert markup is None
        assert bridge.store.db.execute("SELECT COUNT(*) FROM option_positions WHERE status='open'").fetchone()[0] == 1
        assert bridge.store.db.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 0
        with pytest.raises(Exception):
            bridge.options_paper.commit_paper_trade(222, {"id": "abcdabcdabcd"})

    asyncio.run(run())


def test_mocked_gemini_tool_round_trip(tmp_path):
    bridge = bridge_for(tmp_path)
    calls = []

    def handler(request: httpx.Request):
        body = json.loads(request.content.decode())
        calls.append((str(request.url), body, request.headers["authorization"]))
        if not any(item.get("role") == "tool" for item in body["messages"]):
            payload = {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "type": "function",
                            "function": {"name": "get_quote", "arguments": '{"symbol":"SPY"}'},
                            "extra_content": {"google": {"thought_signature": "sig-1"}},
                        }],
                    }
                }]
            }
        else:
            tool_body = next(item["content"] for item in body["messages"] if item["role"] == "tool")
            assert "500.5" in tool_body
            payload = {"choices": [{"message": {"role": "assistant", "content": "سعر SPY هو 500.5"}}]}
        return httpx.Response(200, json=payload)

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        worker = ChatWorker(bridge, client=client)
        text, markup = await worker.handle_text(OWNER, "كم سعر SPY؟")
        assert text.startswith("سعر SPY هو 500.5")
        assert markup is None
        assert calls[0][0] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        assert calls[0][1]["model"] == "gemini-flash-lite-latest"
        assert calls[0][2] == "Bearer test-gemini-key"
        assert calls[0][1]["messages"][0]["role"] == "system"
        assert "Arabic" in calls[0][1]["messages"][0]["content"]
        follow = calls[1][1]["messages"]
        echoed = next(item for item in follow if item["role"] == "assistant")
        result = next(item for item in follow if item["role"] == "tool")
        assert echoed["tool_calls"][0]["id"] == result["tool_call_id"] == "call_1"
        assert echoed["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig-1"
        assert bridge.store.db.execute("SELECT COUNT(*) FROM option_positions").fetchone()[0] == 0
        ignored = await worker.handle_text(222, "hello")
        assert ignored is None
        assert len(calls) == 2

    asyncio.run(run())


def test_missing_key_skips_the_model(tmp_path):
    bridge = bridge_for(tmp_path, ai_api_key="")

    def handler(_request):
        raise AssertionError("the model must not be called")

    async def run():
        worker = ChatWorker(bridge, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        text, markup = await worker.handle_text(OWNER, "مرحبا")
        assert "غير مهيأة" in text
        assert markup is None
        kind = classify_update(text_update(OWNER, "/optionpnl", command=True), bridge.config)
        assert kind == "command"

    asyncio.run(run())


def test_chat_modules_stay_on_gemini_and_off_the_broker():
    import telegram_bridge.ai_chat as chat
    import telegram_bridge.worker as worker
    root = __import__("pathlib").Path(chat.__file__).resolve().parent
    blob = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("ai_*.py"))
    blob += "\n" + __import__("pathlib").Path(worker.__file__).read_text(encoding="utf-8")
    folded = blob.casefold()
    assert "alpaca" not in folded
    assert "gemini_api_key" in folded
    assert "gemini-flash-lite-latest" in folded
    assert "https://generativelanguage.googleapis.com/v1beta/openai/" in blob
