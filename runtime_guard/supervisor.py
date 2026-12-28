"""Fail-closed startup checks and bounded supervision for the Telegram worker.

This module never submits broker orders. It only starts the existing Telegram
worker, restarts it a bounded number of times after unexpected exits, and sends
owner-only operational notifications.
"""
from __future__ import annotations

import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .health import HealthTransitions, check_health

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

_TOKEN = re.compile(r"[0-9]{5,16}:[A-Za-z0-9_-]{30,80}")
MAX_RESTARTS = 3


@dataclass(frozen=True)
class RestartPolicy:
    max_restarts: int = MAX_RESTARTS
    base_delay_seconds: float = 2.0
    max_delay_seconds: float = 30.0

    def __post_init__(self) -> None:
        if type(self.max_restarts) is not int or not 0 <= self.max_restarts <= 10:
            raise ValueError("max_restarts must be an integer from 0 to 10")
        if not math.isfinite(self.base_delay_seconds) or self.base_delay_seconds <= 0:
            raise ValueError("base_delay_seconds must be finite and positive")
        if not math.isfinite(self.max_delay_seconds) or self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("max_delay_seconds must be finite and at least base_delay_seconds")


def validate_environment(env: Mapping[str, str], data_dir: Path) -> None:
    """Validate required Telegram credentials and writable persistent storage."""
    token = str(env.get("TELEGRAM_BOT_TOKEN", "")).strip()
    if not _TOKEN.fullmatch(token):
        raise ValueError("TELEGRAM_BOT_TOKEN is missing or malformed")

    raw_owner = str(env.get("TELEGRAM_OWNER_CHAT_ID", "")).strip()
    if not raw_owner.isdigit():
        raise ValueError("TELEGRAM_OWNER_CHAT_ID must be a positive integer")
    owner = int(raw_owner)
    if owner <= 0 or owner >= 2**53:
        raise ValueError("TELEGRAM_OWNER_CHAT_ID must be a positive integer")

    directory = Path(data_dir)
    if not directory.is_dir():
        raise ValueError("Persistent data directory does not exist")
    try:
        with tempfile.NamedTemporaryFile(prefix=".telegram-preflight-", dir=directory):
            pass
    except OSError:
        raise ValueError("Persistent data directory is not writable") from None


def _lock(handle) -> None:
    """Take an exclusive lock without waiting. The system drops it if the process dies."""
    if fcntl is not None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)


def acquire_instance_lock(data_dir: Path):
    """Hold an advisory lock so two containers sharing /data cannot poll Telegram."""
    lock_path = Path(data_dir) / ".telegram-worker.lock"
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        os.chmod(lock_path, 0o600)
        _lock(handle)
    except (BlockingIOError, PermissionError):
        handle.close()
        raise RuntimeError("Another Telegram worker already owns this data directory.") from None
    except Exception:
        handle.close()
        raise
    return handle


def notify_owner(env: Mapping[str, str], message: str) -> None:
    """Best-effort Telegram notification; never log or expose the bot token."""
    token = str(env.get("TELEGRAM_BOT_TOKEN", "")).strip()
    owner = str(env.get("TELEGRAM_OWNER_CHAT_ID", "")).strip()
    if not _TOKEN.fullmatch(token) or not owner.isdigit():
        return
    body = urllib.parse.urlencode({"chat_id": owner, "text": message}).encode()
    request = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            response.read(256)
    except Exception:
        # Notification failure must never mask the worker's real exit status.
        return


def supervise(
    command: Sequence[str],
    env: Mapping[str, str],
    *,
    policy: RestartPolicy | None = None,
    process_factory: Callable[..., object] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
    notifier: Callable[[Mapping[str, str], str], None] = notify_owner,
    healthcheck: Callable[[], Sequence[str]] | None = None,
    health_interval_seconds: float = 60.0,
) -> int:
    """Run the worker and apply a finite exponential-backoff restart budget."""
    if not command:
        raise ValueError("worker command cannot be empty")
    policy = policy or RestartPolicy()
    if not math.isfinite(health_interval_seconds) or not 5 <= health_interval_seconds <= 3600:
        raise ValueError("health_interval_seconds must be between 5 and 3600")
    if process_factory is None:
        process_factory = subprocess.Popen

    stopping = False
    current_process = None
    previous_handlers: dict[int, object] = {}

    def stop_worker(signum, _frame) -> None:
        nonlocal stopping
        stopping = True
        process = current_process
        if process is not None:
            try:
                # Windows can only terminate a child; Ctrl+C reaches the whole console by itself.
                if process.poll() is None and (os.name != "nt" or signum != signal.SIGINT):
                    process.send_signal(signum)
            except Exception:
                pass

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, stop_worker)
        except (ValueError, OSError):
            # Embedded/test environments may not run in the main thread.
            continue

    def safe_notify(message: str) -> None:
        try:
            notifier(env, message)
        except Exception:
            # A failed notification must not prevent recovery or mask the worker exit.
            return

    restart_count = 0
    try:
        while True:
            try:
                current_process = process_factory(list(command), env=dict(env))
                if healthcheck is None:
                    exit_code = int(current_process.wait())
                else:
                    transitions = HealthTransitions()

                    def inspect_health() -> tuple[str, ...]:
                        try:
                            issues = tuple(healthcheck())
                        except Exception:
                            issues = ("healthcheck_internal_error",)
                        transition = transitions.observe(issues)
                        if transition is None:
                            return issues
                        state, changed = transition
                        details = ", ".join(changed)
                        if state == "degraded":
                            message = f"تنبيه استباقي: حالة البوت متدهورة ({details})."
                        else:
                            message = f"تم حل الخلل: ({details})."
                        safe_notify(message + " لم يتم تنفيذ أي تداول.")
                        print(message, file=sys.stderr)
                        return issues

                    initial_issues = inspect_health()
                    if restart_count > 0 and not initial_issues:
                        safe_notify("تمت إعادة تشغيل العامل بنجاح، وفحوصات الصحة الأولية سليمة. لم يتم تنفيذ أي تداول.")
                    while True:
                        try:
                            exit_code = int(current_process.wait(timeout=health_interval_seconds))
                            break
                        except subprocess.TimeoutExpired:
                            inspect_health()
            except OSError:
                current_process = None
                exit_code = 127
            current_process = None

            if exit_code == 0:
                return 0
            if stopping:
                return 128 + abs(exit_code) if exit_code < 0 else exit_code

            if restart_count >= policy.max_restarts:
                safe_notify(
                    "تنبيه تشغيلي: توقف بوت Telegram بعد استنفاد محاولات الاستعادة. "
                    "لم يتم تنفيذ أي تداول."
                )
                return exit_code

            restart_count += 1
            safe_notify(
                f"تنبيه تشغيلي: توقف عامل Telegram بشكل غير متوقع "
                f"(محاولة الاستعادة {restart_count}/{policy.max_restarts}). "
                "سيتم إعادة تشغيله تلقائياً؛ لم يتم تنفيذ أي تداول."
            )
            delay = min(
                policy.base_delay_seconds * (2 ** (restart_count - 1)),
                policy.max_delay_seconds,
            )
            sleeper(delay)
            if stopping:
                return 128 + signal.SIGTERM
    finally:
        current_process = None
        for sig, handler in previous_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass


def main() -> int:
    env = os.environ.copy()
    config_path = Path(env.get("BRIDGE_CONFIG", "/data/config.json"))
    data_dir = config_path.parent
    try:
        validate_environment(env, data_dir)
        instance_lock = acquire_instance_lock(data_dir)
    except ValueError as exc:
        print(f"Telegram worker preflight failed: {exc}", file=sys.stderr)
        return 78
    except RuntimeError as exc:
        print(f"Telegram worker refused to start: {exc}", file=sys.stderr)
        notify_owner(env, "تنبيه أمني: تم منع تشغيل نسخة مكررة من بوت Telegram على مجلد البيانات نفسه.")
        return 73

    try:
        interval = float(env.get("AUTOPILOT_HEALTH_INTERVAL_SECONDS", "60"))
        if not math.isfinite(interval) or not 5 <= interval <= 3600:
            raise ValueError
    except ValueError:
        print("AUTOPILOT_HEALTH_INTERVAL_SECONDS must be between 5 and 3600.", file=sys.stderr)
        instance_lock.close()
        return 78

    command = [sys.executable, "-m", "telegram_bridge.worker"]
    try:
        return supervise(
            command,
            env,
            healthcheck=lambda: check_health(env, data_dir),
            health_interval_seconds=interval,
        )
    finally:
        instance_lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
