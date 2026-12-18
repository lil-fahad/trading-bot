"""Low-noise, read-only health probes for the long-running Telegram worker."""
from __future__ import annotations

import re
import shutil
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Mapping, Sequence

_SYMBOL = re.compile(r"[A-Z][A-Z0-9.-]{0,14}")
_DEFAULT_MIN_FREE_BYTES = 512 * 1024 * 1024
_DEFAULT_PRICE_MAX_AGE_SECONDS = 5 * 24 * 60 * 60


class HealthTransitions:
    """Emit alerts only when the set of active faults changes."""

    def __init__(self) -> None:
        self._active: tuple[str, ...] = ()

    def observe(self, issues: Sequence[str]) -> tuple[str, tuple[str, ...]] | None:
        current = tuple(sorted(set(issues)))
        if current == self._active:
            return None
        previous = set(self._active)
        current_set = set(current)
        self._active = current
        added = current_set - previous
        recovered = previous - current_set
        if added:
            return ("degraded", tuple(sorted(added)))
        if recovered:
            return ("recovered", tuple(sorted(recovered)))
        return None


def _positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = str(env.get(name, "")).strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return -1
    return value if value > 0 else -1


def _request_json(urlopen: Callable, request: urllib.request.Request) -> dict | None:
    try:
        with urlopen(request, timeout=5) as response:
            import json
            payload = json.loads(response.read(65536).decode("utf-8"))
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _telegram_issues(env: Mapping[str, str], urlopen: Callable) -> list[str]:
    token = str(env.get("TELEGRAM_BOT_TOKEN", "")).strip()
    if not token:
        return ["telegram_api_unreachable"]
    root = f"https://api.telegram.org/bot{token}"
    me = _request_json(urlopen, urllib.request.Request(f"{root}/getMe"))
    if not me or me.get("ok") is not True:
        return ["telegram_api_unreachable"]
    webhook = _request_json(urlopen, urllib.request.Request(f"{root}/getWebhookInfo"))
    if not webhook or webhook.get("ok") is not True:
        return ["telegram_api_unreachable"]
    result = webhook.get("result")
    if isinstance(result, dict) and str(result.get("url", "")).strip():
        return ["telegram_webhook_configured"]
    return []


def _ai_issues(env: Mapping[str, str], urlopen: Callable) -> list[str]:
    api_key = str(env.get("AI_API_KEY") or env.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return []
    base_url = str(
        env.get("AI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    ).strip()
    if not base_url.startswith("https://"):
        return ["ai_api_unreachable"]
    url = urllib.parse.urljoin(base_url.rstrip("/") + "/", "models")
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urlopen(request, timeout=5) as response:
            status = getattr(response, "status", 200)
        return [] if 200 <= int(status) < 300 else ["ai_api_unreachable"]
    except Exception:
        return ["ai_api_unreachable"]


def _storage_issues(env: Mapping[str, str], data_dir: Path, disk_usage: Callable) -> list[str]:
    minimum = _positive_int(env, "AUTOPILOT_MIN_FREE_BYTES", _DEFAULT_MIN_FREE_BYTES)
    issues: list[str] = []
    if minimum < 0:
        issues.append("health_config_invalid")
    else:
        try:
            free = int(disk_usage(data_dir).free)
            if free < minimum:
                issues.append("storage_low")
        except Exception:
            issues.append("storage_unavailable")

    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".db", ".sqlite", ".sqlite3"}:
            continue
        try:
            uri = "file:" + urllib.parse.quote(str(path.resolve())) + "?mode=ro"
            with sqlite3.connect(uri, uri=True, timeout=1) as connection:
                row = connection.execute("PRAGMA quick_check").fetchone()
            if not row or row[0] != "ok":
                issues.append(f"sqlite_integrity_failed:{path.name}")
        except sqlite3.Error:
            issues.append(f"sqlite_integrity_failed:{path.name}")
    return issues


def _price_issues(env: Mapping[str, str], now: float) -> list[str]:
    enabled = str(env.get("ALERTS_ENABLED", "false")).strip().lower()
    if enabled in {"0", "false", "no", "off", ""}:
        return []
    if enabled not in {"1", "true", "yes", "on"}:
        return ["health_config_invalid"]
    raw_symbols = str(env.get("ALERTS_WATCHLIST", "")).strip()
    symbols = tuple(dict.fromkeys(part.strip().upper() for part in raw_symbols.split(",") if part.strip()))
    if not symbols:
        return ["price_watchlist_empty"]
    if any(not _SYMBOL.fullmatch(symbol) for symbol in symbols):
        return ["health_config_invalid"]
    directory_raw = str(env.get("ALERTS_PRICE_CSV_DIR", "")).strip()
    if not directory_raw:
        return ["price_directory_missing"]
    max_age = _positive_int(env, "AUTOPILOT_PRICE_MAX_AGE_SECONDS", _DEFAULT_PRICE_MAX_AGE_SECONDS)
    if max_age < 0:
        return ["health_config_invalid"]
    directory = Path(directory_raw)
    issues: list[str] = []
    for symbol in symbols:
        path = directory / f"{symbol}.csv"
        try:
            age = now - path.stat().st_mtime
        except OSError:
            issues.append(f"price_file_missing:{symbol}")
            continue
        if age > max_age:
            issues.append(f"price_file_stale:{symbol}")
    return issues


def check_health(
    env: Mapping[str, str],
    data_dir: Path,
    *,
    disk_usage: Callable = shutil.disk_usage,
    urlopen: Callable = urllib.request.urlopen,
    now: float | None = None,
) -> tuple[str, ...]:
    """Return stable fault codes. Probes are read-only and never include secrets."""
    stamp = time.time() if now is None else float(now)
    issues: list[str] = []
    issues.extend(_storage_issues(env, Path(data_dir), disk_usage))
    issues.extend(_telegram_issues(env, urlopen))
    issues.extend(_ai_issues(env, urlopen))
    issues.extend(_price_issues(env, stamp))
    return tuple(sorted(set(issues)))
