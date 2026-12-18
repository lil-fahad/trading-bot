"""Secret-safe structured telemetry for Quant runs."""
from __future__ import annotations

import json
import logging
from typing import Any

_ALLOWED_FIELDS = {
    "run_id", "symbol", "mode", "provider", "row_count", "duration_ms",
    "status", "error_type", "model_id", "horizon",
}


class JsonLoggerTelemetry:
    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("quant_stack")

    def emit(self, event: str, **fields: Any) -> None:
        safe = {key: value for key, value in fields.items() if key in _ALLOWED_FIELDS}
        self._logger.info(json.dumps({"event": event, **safe}, sort_keys=True, default=str))
