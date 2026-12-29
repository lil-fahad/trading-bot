"""Read-only summaries of a simulated portfolio."""

from __future__ import annotations

import csv
from collections import Counter
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from .constants import DISCLAIMER, DISCLAIMER_AR, MODULE_TITLE
from .engine import SimConfig
from .errors import SimPortfolioError
from .metrics import expectancy, hit_rate_by_horizon, max_drawdown, profit_factor, sharpe_ratio, total_return, win_rate

_RATIO = Decimal("0.00000001")


def _text_money(value: Decimal) -> str:
    return format(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), "f")


def _text_ratio(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return format(value.quantize(_RATIO, rounding=ROUND_HALF_UP), "f")


def build_summary(
    *,
    portfolio_id: str,
    name: str,
    config: SimConfig,
    cash: Decimal,
    marks: list[tuple[date, Decimal, Decimal, Decimal, Decimal | None]],
    closed_pnls: list[Decimal],
    open_trades: int,
    rejected_trades: int,
    pending_signals: int,
    signal_hits: list[tuple[int, bool | None]],
    exit_reasons: list[str] | None = None,
) -> dict:
    """Assemble the summary dict from already loaded ledger rows."""

    equities = [row[1] for row in marks]
    benchmark = [row[4] for row in marks if row[4] is not None]
    ending = equities[-1] if equities else cash
    total = total_return(config.starting_cash, ending)
    bench_return = total_return(config.starting_cash, benchmark[-1]) if benchmark else None
    excess = None if bench_return is None else total - bench_return
    drawdown = max_drawdown(equities) if equities else Decimal("0")
    sharpe = sharpe_ratio(equities, config.trading_days) if equities else None
    wins = win_rate(closed_pnls)
    factor = profit_factor(closed_pnls)
    trade_expectancy = expectancy(closed_pnls)
    hits = hit_rate_by_horizon(signal_hits)
    hit_payload = {}
    for horizon, row in sorted(hits.items()):
        rate = row["hit_rate"]
        hit_payload[str(horizon)] = {
            "scored": row["scored"],
            "hits": row["hits"],
            "pending": row["pending"],
            "hit_rate": _text_ratio(rate) if isinstance(rate, Decimal) else None,
        }
    return {
        "title": MODULE_TITLE,
        "disclaimer": DISCLAIMER,
        "portfolio_id": portfolio_id,
        "name": name,
        "exchange": config.exchange,
        "timezone": config.timezone,
        "currency": config.currency,
        "fill_rule": config.fill_rule,
        "starting_cash": _text_money(config.starting_cash),
        "equity": _text_money(ending),
        "cash": _text_money(cash if not marks else marks[-1][2]),
        "total_return": _text_ratio(total),
        "benchmark_return": _text_ratio(bench_return),
        "excess_return": _text_ratio(excess),
        "win_rate": _text_ratio(wins),
        "profit_factor": _text_ratio(factor),
        "expectancy": _text_money(trade_expectancy) if trade_expectancy is not None else None,
        "max_drawdown": _text_ratio(drawdown),
        "sharpe": None if sharpe is None else f"{sharpe:.6f}",
        "closed_trades": len(closed_pnls),
        "open_trades": open_trades,
        "rejected_trades": rejected_trades,
        "pending_signals": pending_signals,
        "exits_by_reason": dict(sorted(Counter(exit_reasons or []).items())),
        "signal_hit_rate_by_horizon": hit_payload,
    }


def _percent(text: str | None, *, signed: bool) -> str:
    if text is None:
        return "غير متاح"
    points = (Decimal(text) * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if signed:
        return f"{points:+.2f}%"
    return f"{points:.2f}%"


def arabic_summary(summary: dict) -> str:
    """Telegram-sized Arabic report. Read-only text; it does not place orders."""

    lines = [
        "محفظة التوقعات التجريبية",
        DISCLAIMER_AR,
        f"السوق: {summary['exchange']} ({summary['timezone']})",
        f"العملة: {summary['currency']}",
        f"المعرف: {summary['portfolio_id']}",
        f"النقد الابتدائي: {summary['starting_cash']} USD",
        f"القيمة الحالية: {summary['equity']} USD",
        f"النقد: {summary['cash']} USD",
        f"العائد الكلي: {_percent(summary['total_return'], signed=True)}",
        f"شراء واحتفاظ: {_percent(summary['benchmark_return'], signed=True)}",
        f"الفرق عن المقارنة: {_percent(summary['excess_return'], signed=True)}",
        f"نسبة الصفقات الرابحة: {_percent(summary['win_rate'], signed=False)}",
        f"معامل الربح: {summary['profit_factor'] if summary['profit_factor'] is not None else 'غير متاح'}",
        f"متوسط صافي الصفقة: {summary['expectancy'] if summary['expectancy'] is not None else 'غير متاح'} {summary['currency']}",
        f"أقصى تراجع: {_percent(summary['max_drawdown'], signed=False)}",
        "نسبة شارب: " + (summary["sharpe"] if summary["sharpe"] is not None else "غير متاح"),
        "دقة الإشارة حسب الأفق:",
    ]
    horizons = summary["signal_hit_rate_by_horizon"]
    if not horizons:
        lines.append("لا توجد إشارات اتجاهية مقيّمة بعد.")
    else:
        for horizon in sorted(horizons, key=int):
            row = horizons[horizon]
            lines.append(
                f"- {horizon} جلسات: {_percent(row['hit_rate'], signed=False)} ({row['hits']}/{row['scored']})"
            )
    lines.append(
        f"صفقات مغلقة: {summary['closed_trades']} | مفتوحة: {summary['open_trades']} | مرفوضة: {summary['rejected_trades']}"
    )
    lines.append("لم يُرسل أي أمر، ولم يُستخدم أي وسيط.")
    return "\n".join(lines)


def export_csv(
    directory: Path,
    marks: list[tuple[date, Decimal, Decimal, Decimal, Decimal | None]],
    trades: list[dict[str, str]],
) -> tuple[Path, Path]:
    """Write equity and trade CSV files. Does not modify the ledger."""

    directory = Path(directory)
    if directory.exists() and not directory.is_dir():
        raise SimPortfolioError("CSV export path must be a directory.")
    directory.mkdir(parents=True, exist_ok=True)
    equity_path = directory / "equity.csv"
    trades_path = directory / "trades.csv"
    with equity_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "equity", "cash", "gross", "benchmark_equity"])
        for day, equity, cash, gross, benchmark in marks:
            writer.writerow([
                day.isoformat(),
                _text_money(equity),
                _text_money(cash),
                _text_money(gross),
                "" if benchmark is None else _text_money(benchmark),
            ])
    trade_fields = [
        "signal_id", "symbol", "side", "qty", "entry_date", "entry_close", "entry_fill",
        "entry_fee", "exit_date", "exit_close", "exit_fill", "exit_fee", "pnl", "status",
        "exit_reason",
    ]
    with trades_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=trade_fields)
        writer.writeheader()
        for row in trades:
            writer.writerow({key: row.get(key, "") for key in trade_fields})
    return equity_path, trades_path
