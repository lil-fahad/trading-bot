"""Walk the daily desk over real published days in a throwaway account. No Telegram.

Usage: python scripts/check_daily_desk.py 2026-12-01 2026-12-24
"""
from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


async def main(first: str, last: str) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        from prepare_app import prepare

        sys.path.insert(0, str(prepare(Path(folder) / "app")))
        from telegram_bridge.daily_options import DailyOptionsDesk, session_close_at, status_text
        from telegram_bridge.storage import Store

        bridge = SimpleNamespace(config=SimpleNamespace(allowed_chat_ids=(1,)), store=Store(Path(folder) / "check.sqlite3"), stop=asyncio.Event())
        desk = DailyOptionsDesk(bridge)
        desk.set_running(1, True)
        started = time.monotonic()
        print("latest published day:", await desk.quotes.latest_day(), f"({time.monotonic() - started:.0f}s)", flush=True)
        day = date.fromisoformat(first)
        while day <= date.fromisoformat(last):
            if session_close_at(day) is not None:
                started = time.monotonic()
                try:
                    notes = await desk.step(day.isoformat())
                except ValueError as exc:
                    notes = [f"ERROR {exc}"]
                print(day, f"{time.monotonic() - started:.0f}s", f"equity {desk.equity():.2f}", *notes, sep="\n  ", flush=True)
            day += timedelta(days=1)
        print(status_text(desk.status()))
        await desk.close()


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:3]))
