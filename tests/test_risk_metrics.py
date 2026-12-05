"""Additional risk-statistic tests for paper portfolio reporting."""

from decimal import Decimal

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
