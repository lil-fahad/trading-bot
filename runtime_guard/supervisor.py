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
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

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
    try:
        owner = int(raw_owner)
    except (TypeError, ValueError):
        raise ValueError("TELEGRAM_OWNER_CHAT_ID must be a positive integer") from None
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
) -> int:
    """Run the worker and apply a finite exponential-backoff restart budget."""
    if not command:
        raise ValueError("worker command cannot be empty")
    policy = policy or RestartPolicy()
    if process_factory is None:
        import subprocess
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
                if process.poll() is None:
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
                exit_code = int(current_process.wait())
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
    except ValueError as exc:
        print(f"Telegram worker preflight failed: {exc}", file=sys.stderr)
        return 78

    command = [sys.executable, "-m", "telegram_bridge.worker"]
    return supervise(command, env)


if __name__ == "__main__":
    raise SystemExit(main())
