from decimal import Decimal
from pathlib import Path

from scripts.run_real_market_backtest import trade_statistics, validate_horizon
from pretrained_forecast.settings import MAX_HORIZON


def test_trade_statistics_uses_net_closed_trade_pnl(tmp_path: Path):
    trades = tmp_path / "trades.csv"
    trades.write_text(
        "status,pnl\nclosed,120.00\nclosed,-40.00\nopen,999.00\nclosed,20.00\n",
        encoding="utf-8",
    )

    stats = trade_statistics(trades)

    assert stats["profit_factor"] == "3.5000"
    assert stats["expectancy_usd"] == "33.33"
    assert stats["gross_profit_usd"] == "140.00"
    assert stats["gross_loss_usd"] == "40.00"


def test_profit_factor_is_undefined_when_no_losing_trades(tmp_path: Path):
    trades = tmp_path / "trades.csv"
    trades.write_text("status,pnl\nclosed,10.00\nclosed,0.00\n", encoding="utf-8")

    stats = trade_statistics(trades)

    assert stats["profit_factor"] is None
    assert stats["expectancy_usd"] == "5.00"


def test_backtest_horizon_reserves_one_model_step_for_next_close():
    assert validate_horizon(MAX_HORIZON - 1) == 63
    try:
        validate_horizon(MAX_HORIZON)
    except ValueError as exc:
        assert "one extra forecast step" in str(exc)
    else:
        raise AssertionError("A 64-session holding horizon must be rejected.")
