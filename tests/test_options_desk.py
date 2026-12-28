import math
from datetime import date

import pytest

from options_desk import DeskLimits, DeskState, ExecutionModel, black_scholes, entry_block, exit_reason, size_contracts, strike_for_delta
from options_desk.__main__ import align, main
from options_desk.backtest import SIGNALS, STRUCTURES, run
from sim_portfolio.market import nyse_sessions

LIMITS = DeskLimits()


def test_black_scholes_reference_value_and_parity():
    # Hull, S=42 K=40 r=10% sigma=20% T=0.5: call 4.76, put 0.81.
    call = black_scholes("call", 42, 40, 0.5, 0.2, rate=0.10, dividend=0.0)
    put = black_scholes("put", 42, 40, 0.5, 0.2, rate=0.10, dividend=0.0)
    assert (round(call.price, 2), round(put.price, 2)) == (4.76, 0.81)
    assert call.price - put.price == pytest.approx(42 - 40 * math.exp(-0.05))


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    def price(spot=100.0, years=0.1, vol=0.25):
        return black_scholes(kind, spot, 102, years, vol).price

    greeks = black_scholes(kind, 100, 102, 0.1, 0.25)
    assert greeks.delta == pytest.approx((price(100.01) - price(99.99)) / 0.02, abs=1e-5)
    assert greeks.gamma == pytest.approx((price(100.1) - 2 * price() + price(99.9)) / 0.01, abs=1e-4)
    assert greeks.vega_per_point == pytest.approx((price(vol=0.2501) - price(vol=0.2499)) / 0.02, abs=1e-5)
    assert greeks.theta_per_day == pytest.approx((price(years=0.0999) - price(years=0.1001)) / 0.0002 / 365, abs=1e-4)


def test_expired_options_are_worth_intrinsic():
    assert black_scholes("call", 105, 100, 0, 0.2).price == 5
    assert black_scholes("put", 105, 100, 0, 0.2).price == 0


@pytest.mark.parametrize("kind", ["call", "put"])
def test_strike_selection_hits_the_requested_delta(kind):
    strike = strike_for_delta(kind, 500, 0.30, 21 / 252, 0.18)
    assert abs(black_scholes(kind, 500, strike, 21 / 252, 0.18).delta) == pytest.approx(0.30, abs=0.02)


def test_execution_always_costs_money():
    model = ExecutionModel()
    for mid in (0.01, 0.5, 2.0, 20.0):
        assert model.buy(mid) > mid > model.sell(mid) >= 0


def state(**overrides):
    return DeskState(**{"equity": 100_000.0, "day_start_equity": 100_000.0, "peak_equity": 100_000.0, **overrides})


@pytest.mark.parametrize("overrides, words", [
    ({"halted": True}, "drawdown halt"),
    ({"equity": 84_000.0, "day_start_equity": 84_000.0}, "drawdown halt"),
    ({"equity": 97_000.0}, "daily paper loss"),
    ({"consecutive_losses_today": 3}, "consecutive loss"),
    ({"trades_today": 4}, "daily trade limit"),
    ({"minutes_to_close": 44.0}, "session close"),
    ({"minutes_since_exit": 29.0}, "cooling down"),
    ({"open_directions": ("call",)}, "same-direction"),
])
def test_each_entry_block(overrides, words):
    assert words in entry_block(LIMITS, state(**overrides), "call")


def test_entries_are_allowed_when_nothing_is_wrong():
    assert entry_block(LIMITS, state(open_directions=("put",), minutes_since_exit=31.0), "call") is None


def test_size_uses_the_whole_premium_and_the_remaining_budget():
    assert size_contracts(LIMITS, 100_000, 0, 250) == 4
    assert size_contracts(LIMITS, 100_000, 1_600, 250) == 1
    assert size_contracts(LIMITS, 100_000, 0, 1_001) == 0
    assert size_contracts(LIMITS, 100_000, 0, 1) == LIMITS.max_contracts
    assert size_contracts(LIMITS, 100_000, 0, 0) == 0


@pytest.mark.parametrize("bid, best, left, reversed_signal, expected", [
    (1.50, 1.50, 300, False, "stop"),
    (2.70, 2.70, 300, False, "target"),
    (2.20, 2.44, 300, False, "profit_lock"),
    (2.24, 2.44, 300, False, None),
    (2.10, 2.10, 15, False, "flat_before_expiry"),
    (2.10, 2.10, 300, True, "signal_reversal"),
    (2.10, 2.10, 0, False, "expiry"),
    (2.10, 2.10, 300, False, None),
])
def test_exit_rules(bid, best, left, reversed_signal, expected):
    assert exit_reason(LIMITS, entry=2.0, bid=bid, best_bid=best, minutes_to_expiry=left,
                       reversed_signal=reversed_signal) == expected


@pytest.mark.parametrize("bad", [{"risk_per_trade": 1}, {"risk_per_trade": 0.5}, {"max_contracts": 0}, {"daily_loss": 1.5}])
def test_unsafe_limits_are_rejected(bad):
    with pytest.raises(ValueError):
        DeskLimits(**bad)


DAYS = nyse_sessions(date(2019, 1, 2), date(2021, 12, 31))


def path(count=700):
    return [100 * math.exp(0.0004 * i + 0.06 * math.sin(i / 17) + 0.01 * math.sin(i * 2.1)) for i in range(count)]


@pytest.mark.parametrize("structure", STRUCTURES, ids=lambda item: item.name)
@pytest.mark.parametrize("signal", SIGNALS)
def test_backtest_never_reads_the_future_and_books_balance(signal, structure):
    closes, vol = path(), [0.18 + 0.05 * math.sin(i / 40) for i in range(700)]
    full, trades = run(DAYS[:700], closes, vol, SIGNALS[signal], structure)
    # The last tenor of a run opens nothing new, so compare before it.
    cut, _ = run(DAYS[:500], closes[:500], vol[:500], SIGNALS[signal], structure)
    assert full[:478] == cut[:478]
    assert trades
    for trade in trades:
        assert trade.pnl > -0.0201 * max(full)
    if trades[-1].closed <= DAYS[699] and full[-1] == pytest.approx(100_000 + sum(t.pnl for t in trades)):
        return
    # Otherwise the difference is exactly one position still open at the end.
    assert abs(full[-1] - 100_000 - sum(t.pnl for t in trades)) < 0.05 * full[-1]


def test_vix_gaps_reuse_the_past_and_large_gaps_fail():
    days = DAYS[:300]
    vix = {day: 15.0 + index for index, day in enumerate(days)}
    del vix[days[10]]
    levels, carried = align(days, vix)
    assert (levels[10], carried) == (levels[9], 1)
    for day in days[20:30]:
        del vix[day]
    with pytest.raises(ValueError):
        align(days, vix)


def test_cli_writes_a_report(tmp_path, capsys):
    days = nyse_sessions(date(2010, 1, 4), date(2017, 12, 29))
    closes = [1000 * math.exp(0.0002 * i + 0.05 * math.sin(i / 23)) for i in range(len(days))]
    for name, column, values in (("i.csv", "close", closes), ("v.csv", "CLOSE", [18.0] * len(days))):
        (tmp_path / name).write_text(f"date,{column}\n" + "".join(f"{d},{v:.4f}\n" for d, v in zip(days, values)))
    args = ["--index", str(tmp_path / "i.csv"), "--vix", str(tmp_path / "v.csv"), "--output", str(tmp_path / "out")]
    assert main(args) == 0
    assert "Verdict" in (tmp_path / "out" / "options.md").read_text()
    (tmp_path / "v.csv").write_text("date,close\n2010-01-04,18\n")
    assert main(args) == 2
