"""Additional risk-statistic tests for paper portfolio reporting."""

from datetime import date
from decimal import Decimal

from sim_portfolio.engine import SimConfig
from sim_portfolio.reports import arabic_summary, build_summary
from sim_portfolio.metrics import expectancy, profit_factor


def test_profit_factor_uses_net_closed_trade_pnls():
    assert profit_factor([
        Decimal("120"), Decimal("-40"), Decimal("30"), Decimal("-10")
    ]) == Decimal("3")


def test_profit_factor_is_undefined_without_losses_or_trades():
    assert profit_factor([]) is None
    assert profit_factor([Decimal("10"), Decimal("5")]) is None
    assert profit_factor([Decimal("-10"), Decimal("-5")]) == Decimal("0")


def test_expectancy_is_average_net_pnl_per_closed_trade():
    assert expectancy([
        Decimal("120"), Decimal("-40"), Decimal("30"), Decimal("-10")
    ]) == Decimal("25")
    assert expectancy([]) is None


def test_portfolio_summary_surfaces_new_trade_metrics():
    summary = build_summary(
        portfolio_id="risk-check",
        name="Risk check",
        config=SimConfig(starting_cash=Decimal("10000")),
        cash=Decimal("10100"),
        marks=[(date(2024, 1, 2), Decimal("10100"), Decimal("10100"), Decimal("0"), Decimal("10000"))],
        closed_pnls=[Decimal("120"), Decimal("-40"), Decimal("30"), Decimal("-10")],
        open_trades=0,
        rejected_trades=0,
        pending_signals=0,
        signal_hits=[],
    )
    assert summary["profit_factor"] == "3.00000000"
    assert summary["expectancy"] == "25.00"


def test_arabic_report_includes_trade_quality_metrics():
    summary = build_summary(
        portfolio_id="risk-check",
        name="Risk check",
        config=SimConfig(starting_cash=Decimal("10000")),
        cash=Decimal("10100"),
        marks=[(date(2024, 1, 2), Decimal("10100"), Decimal("10100"), Decimal("0"), Decimal("10000"))],
        closed_pnls=[Decimal("120"), Decimal("-40"), Decimal("30"), Decimal("-10")],
        open_trades=0,
        rejected_trades=0,
        pending_signals=0,
        signal_hits=[],
    )
    report = arabic_summary(summary)
    assert "معامل الربح: 3.00000000" in report
    assert "متوسط صافي الصفقة: 25.00 USD" in report


def test_profit_factor_ignores_break_even_trades():
    assert profit_factor([
        Decimal("50"), Decimal("0"), Decimal("-25")
    ]) == Decimal("2")
    assert expectancy([
        Decimal("50"), Decimal("0"), Decimal("-25")
    ]) == Decimal("25") / Decimal("3")
