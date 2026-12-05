"""Deliver alert text through telegram_bridge.telegram.TelegramAPI.

Messages go only to TELEGRAM_OWNER_CHAT_ID. The token is read to construct the
existing API client and is never logged.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .config import parse_owner_chat_id
from .errors import AlertConfigError, AlertSafetyError
from .messages import ensure_disclaimer

_TOKEN = re.compile(r"[0-9]{5,16}:[A-Za-z0-9_-]{30,80}")
_MAX_UNITS = 4096


class OwnerOnlySender:
    def __init__(self, owner_chat_id: int, api: Any):
        self._owner_chat_id = parse_owner_chat_id(owner_chat_id)
        self._api = api

    def __repr__(self) -> str:
        return "OwnerOnlySender(chat='owner')"

    async def send(self, text: str, **extra: object) -> dict:
        if extra:
            raise AlertSafetyError("Alerts can be delivered only to TELEGRAM_OWNER_CHAT_ID.")
        body = ensure_disclaimer(text)
        if not body.strip() or len(body.encode("utf-16-le")) // 2 > _MAX_UNITS:
            raise AlertSafetyError("Alert text must be 1 to 4096 UTF-16 code units.")
        result = await self._api.call(
            "sendMessage",
            chat_id=self._owner_chat_id,
            text=body,
            link_preview_options={"is_disabled": True},
        )
        if not isinstance(result, dict):
            raise AlertSafetyError("Telegram send returned an unexpected payload.")
        return result


def owner_sender_from_env(env: Mapping[str, str]) -> OwnerOnlySender:
    owner = parse_owner_chat_id(env.get("TELEGRAM_OWNER_CHAT_ID"))
    token = str(env.get("TELEGRAM_BOT_TOKEN", "")).strip()
    if not _TOKEN.fullmatch(token):
        raise AlertConfigError("TELEGRAM_BOT_TOKEN is invalid.")
    from telegram_bridge.telegram import TelegramAPI

    return OwnerOnlySender(owner, TelegramAPI(token))
