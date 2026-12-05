"""Logging helpers that strip Telegram bot tokens before a record is emitted."""
from __future__ import annotations

import logging
import re

_TOKEN = re.compile(r"[0-9]{5,16}:[A-Za-z0-9_-]{30,80}")


def _redact(value: object) -> object:
    if isinstance(value, str):
        return _TOKEN.sub("[redacted]", value)
    return value


class SecretRedactionFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = _redact(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(_redact(arg) for arg in record.args)
        elif isinstance(record.args, dict):
            record.args = {key: _redact(val) for key, val in record.args.items()}
        return True


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not any(isinstance(item, SecretRedactionFilter) for item in logger.filters):
        logger.addFilter(SecretRedactionFilter())
    return logger
