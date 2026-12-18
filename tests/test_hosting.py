import hashlib
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_image_is_a_poller_without_a_port():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "EXPOSE" not in dockerfile
    assert 'CMD ["python", "-m", "runtime_guard.supervisor"]' in dockerfile
    assert "COPY runtime_guard /app/runtime_guard" in dockerfile
    supervisor = (ROOT / "runtime_guard/supervisor.py").read_text(encoding="utf-8")
    assert '[sys.executable, "-m", "telegram_bridge.worker"]' in supervisor
    assert "acquire_instance_lock(data_dir)" in supervisor
    assert "healthcheck=lambda: check_health(env, data_dir)" in supervisor
    health = (ROOT / "runtime_guard/health.py").read_text(encoding="utf-8")
    assert "PRAGMA quick_check" in health
    assert "getWebhookInfo" in health
    assert "AUTOPILOT_PRICE_MAX_AGE_SECONDS" in health
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "unless-stopped" in compose
    assert "ports:" not in compose
    assert "/data" in compose
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert ".env" in ignore
    assert "profiles: [\"alerts\"]" in compose
    assert 'command: ["python", "-m", "forecast_alerts"]' in compose


def test_workflow_builds_ghcr_and_keeps_deploy_off():
    workflow = (ROOT / ".github/workflows/container.yml").read_text(encoding="utf-8")
    assert "ghcr.io/lil-fahad/trading-bot" in workflow
    assert "packages: write" in workflow
    assert "secrets.GITHUB_TOKEN" in workflow
    assert "github.event_name != 'pull_request'" in workflow
    assert "github.event.inputs.deploy == 'true'" in workflow
    assert "DEPLOY_HOST" in workflow and "DEPLOY_USER" in workflow and "DEPLOY_SSH_KEY" in workflow
    assert "Oracle Cloud" in workflow
    assert "set -x" not in workflow
    assert "echo \"$TELEGRAM_BOT_TOKEN\"" not in workflow
    assert "echo \"$AI_API_KEY\"" not in workflow
    assert "echo \"$SECRET_GEMINI_API_KEY\"" not in workflow
    assert "secrets.GEMINI_API_KEY" in workflow
    assert "chmod 600" in workflow
    assert "docker compose up -d" in workflow
    assert "ALERTS_ENABLED" in workflow
    assert "PRETRAINED_FORECAST_ENABLED" in workflow
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    example_values = {
        key.strip(): value.strip()
        for line in example.splitlines()
        if line.strip() and not line.lstrip().startswith("#") and "=" in line
        for key, value in [line.split("=", 1)]
    }
    for key in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_OWNER_CHAT_ID", "AI_API_KEY", "GEMINI_API_KEY"):
        assert example_values.get(key, "") == ""
    assert "gemini-flash-lite-latest" in readme
    assert "gemini-3.5-flash-lite" in readme
    assert "https://generativelanguage.googleapis.com/v1beta/openai/" in readme
    assert "aistudio.google.com/apikey" in readme
    assert "Oracle Cloud Always Free" in readme
    assert "GEMINI_API_KEY" in example
    assert "gemini-3.5-flash-lite" in example
    assert "ALERTS_ENABLED=false" in example
    assert "ALERTS_WATCHLIST" in example


def test_temporary_telegram_session_is_manual_and_bounded():
    workflow = (ROOT / ".github/workflows/telegram-session.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in workflow
    assert "schedule:" not in workflow
    assert "TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}" in workflow
    assert "TELEGRAM_OWNER_CHAT_ID: ${{ secrets.TELEGRAM_OWNER_CHAT_ID }}" in workflow
    assert "AI_API_KEY: ${{ secrets.AI_API_KEY }}" in workflow
    assert "GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}" in workflow
    assert "if: github.ref == 'refs/heads/main'" in workflow
    assert "timeout --signal=INT --kill-after=15s 5m" in workflow
    assert "DEPLOY_SSH_KEY" not in workflow
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "SQLite state are temporary" in readme


def test_source_part_checksums_match_the_dockerfile():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    hashes = re.findall(r"[0-9a-f]{64}", dockerfile)
    assert len(hashes) == 2
    count = int(re.search(r"for i in range\((\d+)\)", dockerfile).group(1))
    parts = sorted(ROOT.glob("source.part.*"))
    assert [path.name for path in parts] == [f"source.part.{i:02d}" for i in range(count)]
    encoded = "".join(path.read_text().strip() for path in parts)
    assert hashlib.sha256(encoded.encode()).hexdigest() == hashes[0]
    raw = __import__("base64").b64decode(encoded, validate=True)
    assert hashlib.sha256(raw).hexdigest() == hashes[1]
