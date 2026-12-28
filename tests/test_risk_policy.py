import json
import sqlite3
from decimal import Decimal as D

import pytest

from sim_portfolio import ForecastSignal, PriceBar, RiskPolicy, SimConfig, SimPortfolioError, SimulatedPortfolio
from sim_portfolio.__main__ import main as cli
from sim_portfolio.engine import simulate
from sim_portfolio.ledger import config_from_dict, config_to_dict
from sim_portfolio.market import nyse_sessions
from sim_portfolio.risk import (
    HALT_DAILY_LOSS,
    HALT_DRAWDOWN,
    REJECT_MAX_POSITIONS,
    REJECT_NO_VOLATILITY,
    volatility_scale,
)
from datetime import date

DAYS = nyse_sessions(date(2024, 1, 2), date(2024, 6, 28))


def bars(closes, symbol="AAPL"):
    return [PriceBar(day, D(str(close)), symbol) for day, close in zip(DAYS, closes)]


def long(index, horizon, symbol="AAPL", direction="long"):
    return ForecastSignal(symbol, DAYS[index], horizon, direction, signal_id=f"{symbol}-{index}")


def run(prices, signals, risk, **overrides):
    settings = {"starting_cash": D("10000"), "fee_bps": D("0"), "slippage_bps": D("0"), "fraction": D("1")}
    settings.update(overrides)
    return simulate(SimConfig(risk=risk, **settings), prices, signals)


def test_empty_policy_matches_no_policy():
    prices = bars([100, 101, 90, 95, 105, 104])
    signals = [long(0, 3)]
    plain, empty = run(prices, signals, None), run(prices, signals, RiskPolicy())
    assert plain == empty
    assert plain.lots[0].exit_reason == "horizon"


def test_stop_is_seen_at_one_close_and_filled_at_the_next():
    result = run(bars([100, 100, 89, 80, 120, 120, 120]), [long(0, 5)], RiskPolicy(stop_loss=D("0.10")))
    lot = result.lots[0]
    assert lot.exit_reason == "stop_loss"
    assert lot.exit_date == DAYS[3]
    # The breach was at 89, but the honest fill is the following close.
    assert lot.exit_fill == D("80")
    assert result.marks[-1].equity == D("8000.00")


def test_trailing_stop_measures_from_the_best_close():
    lot = run(bars([100, 100, 130, 116, 115, 140, 140]), [long(0, 5)], RiskPolicy(trailing_stop=D("0.10"))).lots[0]
    assert (lot.exit_reason, lot.exit_date, lot.exit_fill) == ("trailing_stop", DAYS[4], D("115"))


def test_short_stop_uses_the_opposite_direction():
    lot = run(
        bars([100, 100, 111, 112, 90, 90, 90]),
        [long(0, 5, direction="short")],
        RiskPolicy(stop_loss=D("0.10")),
        allow_short=True,
    ).lots[0]
    assert (lot.exit_reason, lot.exit_fill) == ("stop_loss", D("112"))


def test_horizon_exit_wins_when_both_fall_on_the_same_session():
    lot = run(bars([100, 100, 80, 82]), [long(0, 2)], RiskPolicy(stop_loss=D("0.10"))).lots[0]
    assert (lot.exit_reason, lot.exit_date) == ("horizon", DAYS[3])


def test_drawdown_halt_liquidates_blocks_and_resumes_after_cooldown():
    prices = bars([100, 100, 79, 78, 78, 78, 78, 78, 78])
    signals = [long(0, 7), long(3, 1), long(5, 1)]
    risk = RiskPolicy(max_drawdown=D("0.20"), drawdown_cooldown_sessions=3)
    result = run(prices, signals, risk)
    statuses = {score.signal_id: (score.status, score.reject_reason) for score in result.scores}
    assert result.lots[0].exit_reason == "drawdown_halt"
    assert result.lots[0].exit_date == DAYS[3]
    assert statuses["AAPL-3"] == ("rejected", HALT_DRAWDOWN)
    assert statuses["AAPL-5"][0] == "closed"

    permanent = run(prices, signals, RiskPolicy(max_drawdown=D("0.20")))
    assert {score.signal_id: score.status for score in permanent.scores}["AAPL-5"] == "rejected"


def test_daily_loss_limit_blocks_only_the_next_session():
    prices = bars([100, 100, 94, 94, 94, 94, 94])
    signals = [long(0, 1), long(2, 1), long(3, 1)]
    result = run(prices, signals, RiskPolicy(daily_loss_limit=D("0.05")))
    scores = {score.signal_id: score for score in result.scores}
    assert scores["AAPL-2"].reject_reason == HALT_DAILY_LOSS
    assert scores["AAPL-3"].status == "closed"


def test_max_open_positions():
    prices = bars([100] * 5) + bars([50] * 5, "MSFT")
    result = run(prices, [long(0, 2), long(0, 2, "MSFT")], RiskPolicy(max_open_positions=1), fraction=D("0.5"))
    assert [score.reject_reason for score in result.scores] == [None, REJECT_MAX_POSITIONS]


def test_volatility_sizing_shrinks_never_levers_and_ignores_the_fill_close():
    calm = [100 + (index % 2) for index in range(12)]
    risk = RiskPolicy(target_volatility=D("0.05"), volatility_lookback=10)
    base = run(bars([*calm, 101, 101]), [long(11, 1)], risk).lots[0].qty
    assert 0 < base < D("99")
    # A violent fill close changes the price paid, not the volatility estimate.
    shocked = run(bars([*calm, 202, 202]), [long(11, 1)], risk).lots[0].qty
    assert abs(shocked * 2 - base) < D("0.001")
    assert volatility_scale(RiskPolicy(target_volatility=D("4")), [D(100 + i % 2) for i in range(30)], 252) == 1


def test_volatility_sizing_refuses_to_guess_without_history():
    result = run(bars([100, 101, 102]), [long(0, 1)], RiskPolicy(target_volatility=D("0.1")))
    assert result.scores[0].reject_reason == REJECT_NO_VOLATILITY


def test_future_prices_cannot_change_past_equity():
    closes = [100, 100, 95, 88, 97, 103, 90, 85, 99, 101, 104, 80]
    risk = RiskPolicy(stop_loss=D("0.08"), trailing_stop=D("0.07"), max_drawdown=D("0.15"), daily_loss_limit=D("0.05"))
    signals = [long(index, 3) for index in range(0, 9, 2)]
    full = run(bars(closes), signals, risk, fraction=D("0.4"))
    cut = run(bars(closes[:8]), [s for s in signals if s.as_of <= DAYS[7]], risk, fraction=D("0.4"))
    assert full.marks[:8] == cut.marks


@pytest.mark.parametrize("bad", [
    {"stop_loss": 0.1}, {"stop_loss": D("0")}, {"trailing_stop": D("1")}, {"max_drawdown": "nan"},
    {"max_open_positions": 0}, {"max_open_positions": True}, {"volatility_lookback": 2},
    {"drawdown_cooldown_sessions": 5},
])
def test_invalid_policies_are_rejected(bad):
    with pytest.raises(SimPortfolioError):
        RiskPolicy(**bad)


def test_policy_survives_the_ledger_and_old_configs_still_load():
    config = SimConfig(risk=RiskPolicy(stop_loss=D("0.1"), max_drawdown=D("0.2"), drawdown_cooldown_sessions=5))
    assert config_from_dict(json.loads(json.dumps(config_to_dict(config)))) == config
    legacy = config_to_dict(SimConfig())
    legacy.pop("risk")
    assert config_from_dict(legacy).risk is None


def test_existing_ledger_gains_exit_reason_and_reports_it(tmp_path):
    path = tmp_path / "book.sqlite"
    SimulatedPortfolio(path)
    with sqlite3.connect(path) as connection:
        connection.execute("ALTER TABLE trades DROP COLUMN exit_reason")
    summary = SimulatedPortfolio.replay(
        path, "demo", bars([100, 100, 89, 80, 120, 120, 120]), [long(0, 5)],
        SimConfig(risk=RiskPolicy(stop_loss=D("0.10"))),
    )
    assert summary["exits_by_reason"] == {"stop_loss": 1}


def test_cli_passes_risk_limits(tmp_path, capsys):
    prices, signals = tmp_path / "p.csv", tmp_path / "s.csv"
    rows = "".join(f"{bar.date},{bar.close},AAPL\n" for bar in bars([100, 100, 89, 80, 120, 120, 120]))
    prices.write_text("date,close,symbol\n" + rows)
    signals.write_text(f"symbol,as_of,horizon,direction\nAAPL,{DAYS[0]},5,long\n")
    code = cli(["replay", "--ledger", str(tmp_path / "l.sqlite"), "--portfolio", "x", "--prices", str(prices),
                "--signals", str(signals), "--stop-loss", "0.10"])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["exits_by_reason"] == {"stop_loss": 1}
