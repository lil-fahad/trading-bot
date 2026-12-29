"""Long-polling worker. It does not open a web port."""
from __future__ import annotations

import asyncio
import os
import signal
import sys
from pathlib import Path

from .railway_bootstrap import ensure_config_from_env
from .storage import Store
from .telegram import Bridge, TelegramAPI


def main() -> None:
    config_path = Path(os.environ.get("BRIDGE_CONFIG", "/data/config.json"))
    try:
        config = ensure_config_from_env(config_path)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    store = Store(config.data_dir / "bridge.sqlite3")
    api = TelegramAPI(config.bot_token)
    bridge = Bridge(config, store, api)

    async def run() -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, bridge.stop.set)
            except NotImplementedError:
                # Windows event loops have no signal handlers; wake the loop from the plain one.
                signal.signal(sig, lambda *_: loop.call_soon_threadsafe(bridge.stop.set))
        async with bridge.running():
            print("Telegram long-polling worker started.", flush=True)
            await bridge.stop.wait()

    try:
        asyncio.run(run())
    finally:
        store.close()


if __name__ == "__main__":
    main()
