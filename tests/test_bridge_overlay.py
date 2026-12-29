import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from telegram_bridge import commands
from telegram_bridge.railway_bootstrap import ensure_config_from_env

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import local  # noqa: E402
import prepare_app  # noqa: E402

OWNER = 111


def config(**overrides):
    values = {"allowed_chat_ids": (OWNER,), "expected_bot_username": "x_bot", "trading_enabled": False, "trading_chat_id": 0,
              "prediction_enabled": False, "owner_chat_id": OWNER, "market_provider": "csv", "market_csv_dir": None, "market_api_key": ""}
    return SimpleNamespace(**{**values, **overrides})


def parse(text, sender=OWNER, **overrides):
    message = {"message_id": 1, "date": time.time(), "text": text, "chat": {"id": sender, "type": "private"}, "from": {"id": sender},
               "entities": [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]}
    return commands.parse_update({"message": message}, config(**overrides))


def test_help_no_longer_crashes_the_command_queue():
    sent, finished = [], []
    store = SimpleNamespace(
        acquire_lease=lambda owner: True, prepare_prediction_reply=lambda *a: None, finish_prediction_job=lambda *a: finished.append(a),
        next_prediction_job=lambda: {"update_id": 1, "chat_id": OWNER, "response": None, "request": {"verb": "help", "message_id": 1}})

    async def send(chat, text, *_, **__):
        sent.append(text)
        return {"status": "sent"}

    bridge = SimpleNamespace(config=config(), store=store, owner="t", send=send)
    assert asyncio.run(commands.CommandWorker(bridge, None).once())
    assert finished and "/risk" in sent[0] and "/pforecast" in sent[0]


@pytest.mark.parametrize("text", ["/risk", "/replay", "/pnl", "/positions", "/trades", "/stop"])
def test_new_commands_are_owner_only(text):
    assert parse(text)["verb"] == text[1:]
    assert parse(text, sender=222) is None
    assert parse(text, sender=222, allowed_chat_ids=(OWNER, 222)) is None


def test_pause_controls_the_options_desk_unless_stock_trading_owns_it():
    assert parse("/pause")["verb"] == "optionsoff"
    assert parse("/pause", trading_enabled=True, trading_chat_id=OWNER)["verb"] == "pause"


def test_replay_text_reports_a_failure_plainly(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"passes": False, "test_first": "a", "test_last": "b", "leaderboard": [
        {"name": "ridge", "mean": -0.05, "low": -0.09, "high": -0.01}]}))
    assert "لم يجتز" in commands.replay_text(path) and "-5.0%" in commands.replay_text(path)
    assert "لا توجد نتيجة" in commands.replay_text(tmp_path / "missing.json")


def test_state_lives_beside_the_config_file(tmp_path):
    made = ensure_config_from_env(tmp_path / "config.json", {"TELEGRAM_BOT_TOKEN": "12345678:" + "A" * 35, "TELEGRAM_OWNER_CHAT_ID": "111"})
    assert Path(made.data_dir) == tmp_path / "state"
    assert made.trading_enabled is False


def test_prepare_verifies_overlays_and_refuses_foreign_folders(tmp_path):
    app = prepare_app.prepare(tmp_path / "app")
    for name in ("options_paper.py", "commands.py", "worker.py"):
        assert (app / "telegram_bridge" / name).read_bytes() == (ROOT / "bridge_overlay" / name).read_bytes()
    assert (app / "options_desk" / "manager.py").is_file()
    foreign = tmp_path / "mine"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("x")
    with pytest.raises(SystemExit):
        prepare_app.prepare(foreign)
    assert (foreign / "keep.txt").exists()


def test_env_file_parsing(tmp_path):
    path = tmp_path / ".env"
    path.write_text('# note\nA=1\nB="two=2"\n\nC=\n', encoding="utf-8")
    assert local.read_env(path) == {"A": "1", "B": "two=2", "C": ""}
