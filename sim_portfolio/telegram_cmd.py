"""Optional read-only Telegram summary. Off unless the caller enables it.

This module does not connect to Telegram and does not register a bot command.
It never prepares or submits an order.
"""

from __future__ import annotations

import re

from .constants import DISCLAIMER_AR
from .errors import SimPortfolioError
from .ledger import SimulatedPortfolio

_COMMAND = re.compile(r"^/simsummary(?:@([A-Za-z0-9_]{5,32}))?(?:\s+([A-Za-z0-9_-]{1,32}))?$")


def read_only_summary_command(
    text: str,
    sender_chat_id: int,
    book: SimulatedPortfolio,
    *,
    enabled: bool = False,
    owner_chat_id: int | None = None,
    bot_username: str | None = None,
) -> str | None:
    """Return an Arabic summary for the owner, or ``None`` when the command is inactive.

    ``enabled`` defaults to false. A sender who is not ``owner_chat_id`` receives
    ``None`` so the ledger figures are not revealed. Any text other than
    ``/simsummary`` is ignored, including trade commands.
    """

    if enabled is not True:
        return None
    if type(owner_chat_id) is not int or owner_chat_id <= 0:
        return None
    if type(sender_chat_id) is not int or sender_chat_id != owner_chat_id:
        return None
    if not isinstance(text, str) or len(text) > 200:
        return None
    match = _COMMAND.fullmatch(text.strip())
    if match is None:
        return None
    addressed = match.group(1)
    if addressed and bot_username and addressed.casefold() != bot_username.casefold():
        return None
    portfolio_id = match.group(2)
    if portfolio_id is None:
        ids = book.portfolio_ids()
        if len(ids) == 1:
            portfolio_id = ids[0]
        elif not ids:
            return "لا توجد محفظة تجريبية.\n" + DISCLAIMER_AR
        else:
            return "حدد معرف المحفظة. مثال: /simsummary demo\n" + DISCLAIMER_AR
    try:
        return book.arabic_text(portfolio_id)
    except SimPortfolioError:
        return "تعذر عرض المحفظة التجريبية.\n" + DISCLAIMER_AR
