"""Run the forecast signal loop. Exits immediately when alerts are off."""
from __future__ import annotations

import asyncio
import logging
import os
import sys
from collections.abc import Mapping

from .chronos import ChronosAdapter
from .config import AlertConfigError, AlertSettings
from .scheduler import build_loop


def main(env: Mapping[str, str] | None = None) -> int:
    source = os.environ if env is None else env
    try:
        settings = AlertSettings.from_env(source)
    except AlertConfigError as exc:
        print(f"Forecast signal alerts configuration error: {exc}", file=sys.stderr)
        return 2
    if not settings.enabled:
        print("Forecast signal alerts are off (ALERTS_ENABLED=false). No messages sent.")
        return 0
    forecaster = ChronosAdapter()
    if not forecaster.enabled:
        print("Chronos forecaster is disabled. No messages sent.")
        return 0
    try:
        loop = build_loop(settings, source, forecaster=forecaster)
    except AlertConfigError as exc:
        print(f"Forecast signal alerts configuration error: {exc}", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    asyncio.run(loop.run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
