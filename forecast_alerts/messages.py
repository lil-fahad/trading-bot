"""Arabic Telegram text for a forecast signal candidate."""
from __future__ import annotations

from .signals import Signal

DISCLAIMER_AR = "ليست نصيحة مالية، ولم يُنفَّذ أي أمر."
DISCLAIMER_EN = "Not financial advice, no order placed."
_SIDES = {"BUY": "شراء", "SELL": "بيع"}


def ensure_disclaimer(text: str) -> str:
    body = text.rstrip()
    if DISCLAIMER_AR not in body:
        body = f"{body}\n{DISCLAIMER_AR}"
    if DISCLAIMER_EN not in body:
        body = f"{body}\n{DISCLAIMER_EN}"
    return body


def format_alert(signal: Signal) -> str:
    side = _SIDES.get(signal.side)
    if side is None:
        raise ValueError("Signal side must be BUY or SELL.")
    move = signal.expected_return * 100.0
    lines = [
        f"إشارة مرشحة: {side}",
        f"الرمز: {signal.symbol}",
        f"الأفق: {signal.horizon} خطوة",
        "السوق: NYSE — America/New_York",
        f"آخر سعر: {signal.last_price:.2f} USD",
        f"الحركة المتوقعة: {move:+.2f}%",
        f"النطاق: {signal.lower_price:.2f} – {signal.upper_price:.2f} USD",
        DISCLAIMER_AR,
        DISCLAIMER_EN,
    ]
    return "\n".join(lines)
