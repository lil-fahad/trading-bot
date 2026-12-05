"""Short owner-chat text. The reply is a forecast, not an order ticket."""
from __future__ import annotations

from .results import ForecastResult

_ARABIC = {"up": "صعود", "down": "هبوط", "flat": "ثبات"}


def render(result: ForecastResult) -> str:
    median = ", ".join(f"{value:.2f}" for value in result.median)
    low, _mid, high = result.quantiles[-1]
    return "\n".join([
        f"توقع قراءة فقط — {result.model_id}",
        f"الأفق: {result.horizon} | آخر سعر: {result.last_price:.2f} USD",
        f"الوسيط: {median}",
        f"نطاق 10–90% في نهاية الأفق: {low:.2f} – {high:.2f}",
        f"الإشارة: {_ARABIC.get(result.signal, result.signal)} ({result.confidence:.0%})",
        "ليست نصيحة مالية. هذا التوقع لا يرسل أي أمر تداول.",
        result.disclaimer,
    ])
