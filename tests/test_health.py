import json
import sqlite3
from types import SimpleNamespace

from runtime_guard.health import HealthTransitions, check_health


TOKEN = "123456789:" + ("A" * 35)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size=-1):
        return json.dumps(self.payload).encode()


def healthy_urlopen(request, timeout=5):
    url = request.full_url
    if url.endswith("/getMe"):
        return FakeResponse({"ok": True, "result": {"id": 123}})
    if url.endswith("/getWebhookInfo"):
        return FakeResponse({"ok": True, "result": {"url": ""}})
    if url.endswith("/models"):
        return FakeResponse({"data": []})
    raise AssertionError(f"Unexpected health probe: {url}")


def base_env():
    return {
        "TELEGRAM_BOT_TOKEN": TOKEN,
        "TELEGRAM_OWNER_CHAT_ID": "12345",
        "AI_API_KEY": "test-ai-key",
        "AI_BASE_URL": "https://example.test/v1",
    }


def test_healthcheck_reports_healthy_dependencies_and_sqlite(tmp_path):
    db = sqlite3.connect(tmp_path / "state.sqlite3")
    db.execute("CREATE TABLE state (id INTEGER PRIMARY KEY)")
    db.commit()
    db.close()

    issues = check_health(
        base_env(), tmp_path,
        disk_usage=lambda _: SimpleNamespace(free=2 * 1024**3),
        urlopen=healthy_urlopen,
        now=1_800_000_000,
    )

    assert issues == ()


def test_healthcheck_detects_low_disk_and_sqlite_corruption(tmp_path):
    db_path = tmp_path / "broken.sqlite3"
    db_path.write_bytes(b"not a sqlite database")

    issues = check_health(
        base_env(), tmp_path,
        disk_usage=lambda _: SimpleNamespace(free=1),
        urlopen=healthy_urlopen,
    )

    assert "storage_low" in issues
    assert "sqlite_integrity_failed:broken.sqlite3" in issues


def test_healthcheck_detects_telegram_outage_and_webhook_conflict(tmp_path):
    def telegram_bad(request, timeout=5):
        if request.full_url.endswith("/getMe"):
            raise OSError("network down")
        return healthy_urlopen(request, timeout)

    issues = check_health(
        base_env(), tmp_path,
        disk_usage=lambda _: SimpleNamespace(free=2 * 1024**3),
        urlopen=telegram_bad,
    )
    assert "telegram_api_unreachable" in issues

    def webhook_set(request, timeout=5):
        if request.full_url.endswith("/getWebhookInfo"):
            return FakeResponse({"ok": True, "result": {"url": "https://example.test/hook"}})
        return healthy_urlopen(request, timeout)

    issues = check_health(
        base_env(), tmp_path,
        disk_usage=lambda _: SimpleNamespace(free=2 * 1024**3),
        urlopen=webhook_set,
    )
    assert "telegram_webhook_configured" in issues


def test_healthcheck_detects_ai_api_failure_without_leaking_credentials(tmp_path):
    def ai_bad(request, timeout=5):
        if request.full_url.endswith("/models"):
            raise OSError("provider down")
        return healthy_urlopen(request, timeout)

    issues = check_health(
        base_env(), tmp_path,
        disk_usage=lambda _: SimpleNamespace(free=2 * 1024**3),
        urlopen=ai_bad,
    )
    assert "ai_api_unreachable" in issues
    assert "test-ai-key" not in repr(issues)


def test_healthcheck_detects_missing_and_stale_price_files_only_when_alerts_enabled(tmp_path):
    env = base_env() | {
        "ALERTS_ENABLED": "true",
        "ALERTS_WATCHLIST": "AAPL,MSFT",
        "ALERTS_PRICE_CSV_DIR": str(tmp_path / "prices"),
        "AUTOPILOT_PRICE_MAX_AGE_SECONDS": "3600",
    }
    issues = check_health(
        env, tmp_path,
        disk_usage=lambda _: SimpleNamespace(free=2 * 1024**3),
        urlopen=healthy_urlopen,
        now=1_800_000_000,
    )
    assert "price_file_missing:AAPL" in issues
    assert "price_file_missing:MSFT" in issues

    price_dir = tmp_path / "prices"
    price_dir.mkdir()
    stale = price_dir / "AAPL.csv"
    stale.write_text("date,close\n2020-01-01,100\n", encoding="utf-8")
    import os
    os.utime(stale, (1_799_000_000, 1_799_000_000))
    issues = check_health(
        env, tmp_path,
        disk_usage=lambda _: SimpleNamespace(free=2 * 1024**3),
        urlopen=healthy_urlopen,
        now=1_800_000_000,
    )
    assert "price_file_stale:AAPL" in issues
    assert "price_file_missing:MSFT" in issues

    assert check_health(
        base_env(), tmp_path,
        disk_usage=lambda _: SimpleNamespace(free=2 * 1024**3),
        urlopen=healthy_urlopen,
        now=1_800_000_000,
    ) == ()


def test_health_transition_alerts_only_on_change_and_recovery():
    transitions = HealthTransitions()
    assert transitions.observe(()) is None
    assert transitions.observe(("storage_low",)) == ("degraded", ("storage_low",))
    assert transitions.observe(("storage_low",)) is None
    assert transitions.observe(("storage_low", "ai_api_unreachable")) == (
        "degraded", ("ai_api_unreachable", "storage_low")
    )
    assert transitions.observe(("ai_api_unreachable",)) == ("recovered", ("storage_low",))
    assert transitions.observe(()) == ("recovered", ("ai_api_unreachable",))
    assert transitions.observe(()) is None


def test_healthcheck_refuses_insecure_ai_endpoint(tmp_path):
    env = base_env() | {"AI_BASE_URL": "http://example.test/v1"}
    issues = check_health(
        env, tmp_path,
        disk_usage=lambda _: SimpleNamespace(free=2 * 1024**3),
        urlopen=healthy_urlopen,
    )
    assert "ai_api_unreachable" in issues


def test_healthcheck_flags_misspelled_alerts_enabled(tmp_path):
    env = base_env() | {"ALERTS_ENABLED": "tru"}
    issues = check_health(
        env, tmp_path,
        disk_usage=lambda _: SimpleNamespace(free=2 * 1024**3),
        urlopen=healthy_urlopen,
    )
    assert "health_config_invalid" in issues
