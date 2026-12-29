import math
import random
from datetime import date
from decimal import Decimal

import pytest

from sim_portfolio import PriceBar, SimPortfolioError
from sim_portfolio.comparison import (
    RULES,
    Forecast,
    Prediction,
    Rule,
    always_long,
    choose_rule,
    collect_forecasts,
    excess_interval,
    failed_count,
    group_bars,
    last_price,
    qualifies,
    score,
    to_signals,
)
from sim_portfolio.market import nyse_sessions

DAYS = tuple(nyse_sessions(date(2024, 1, 2), date(2024, 12, 31)))
START = DAYS[100]


def series(symbol="AAPL", drift=0.0, seed=1):
    rng = random.Random(seed)
    price, bars = 100.0, []
    for day in DAYS:
        price *= math.exp(drift + rng.gauss(0, 0.01))
        bars.append(PriceBar(day, Decimal(f"{price:.4f}"), symbol))
    return bars


def run(predictor, bars, cost=(1, 5), rule=RULES[1]):
    forecasts = [item for part in group_bars(bars).values()
                 for item in collect_forecasts(predictor, part, start=START, horizon=5, every=5)]
    return score(bars, to_signals(forecasts, rule, horizon=5, source="test"), start=START, end=DAYS[-1],
                 fee_bps=Decimal(cost[0]), slippage_bps=Decimal(cost[1]))


def test_models_only_see_closes_up_to_the_forecast_date():
    bars = series()
    seen = []

    def spy(history, steps):
        seen.append((history[-1].date, steps))
        return last_price(history, steps)

    forecasts = collect_forecasts(spy, bars, start=START, horizon=5, every=5)

    assert [item.as_of for item in forecasts] == [day for day, _ in seen] == list(DAYS[100::5])
    assert {steps for _, steps in seen} == {6}


def test_later_prices_cannot_change_an_earlier_forecast():
    bars = series()
    changed = bars[:150] + [PriceBar(bar.date, bar.close * 3, bar.symbol) for bar in bars[150:]]

    def trend(history, steps):
        last, first = float(history[-1].close), float(history[0].close)
        return Prediction(last, last * last / first, last, last)

    before, after = (collect_forecasts(trend, item, start=START, horizon=5, every=5) for item in (bars, changed))

    assert before[:10] == after[:10]
    assert before != after


def test_naive_forecast_stays_in_cash_and_pays_nothing():
    result = run(last_price, series())
    assert result.summary["trades"] == 0
    assert result.summary["total_return"] == 0
    assert excess_interval(result.returns, result.benchmark, equal_volatility=True) is None


def test_costs_reduce_the_return_by_the_turnover_paid():
    bars = series()
    free, paid = run(always_long, bars, cost=(0, 0)), run(always_long, bars)
    # 31 entries and 30 exits: the last position opens on the final session.
    expected = (1 - 0.0006) ** 61
    ratio = (1 + paid.summary["total_return"]) / (1 + free.summary["total_return"])
    assert free.summary["trades"] == 31
    assert ratio == pytest.approx(expected, abs=0.001)


def test_benchmark_starts_with_the_scoring_period():
    bars = series(drift=0.002)
    result = run(always_long, bars, cost=(0, 0))
    growth = float(bars[-1].close / bars[100].close) - 1
    assert math.prod(1 + value for value in result.benchmark) - 1 == pytest.approx(growth, abs=0.001)


def test_rule_filters_weak_and_negative_forecasts():
    day = DAYS[0]
    items = [Forecast("AAPL", day, value, confidence) for value, confidence in ((0.01, 0.2), (0.01, 0.4), (0.001, 1.0), (-0.05, 1.0))]
    directions = [signal.direction for signal in to_signals(items, Rule("x", 0.35), horizon=5, source="x")]
    assert directions == ["flat", "long", "flat", "flat"]


def test_gate_needs_a_clear_margin_over_both_passive_alternatives():
    good, bad = {"low": 0.01}, {"low": -0.01}
    assert qualifies({"total_return": 0.1}, good, good)
    assert not qualifies({"total_return": 0.1}, bad, good)
    assert not qualifies({"total_return": 0.1}, good, bad)
    assert not qualifies({"total_return": 0.1}, None, None)
    assert not qualifies({"total_return": -0.1}, good, good)


def test_a_series_does_not_beat_itself_and_perfect_foresight_does():
    bars = series()
    lookup = {bar.date: index for index, bar in enumerate(bars)}

    def oracle(history, steps):
        index = lookup[history[-1].date]
        entry, leave = (float(bars[min(index + step, len(bars) - 1)].close) for step in (1, steps))
        last = float(history[-1].close)
        value = last * leave / entry
        return Prediction(last, value, value, value)

    result = run(oracle, bars)
    assert excess_interval(result.benchmark, result.benchmark, equal_volatility=True)["mean"] == 0
    assert excess_interval(result.returns, result.benchmark, equal_volatility=True)["low"] > 0


def test_failed_forecasts_are_counted_and_never_traded():
    forecasts = collect_forecasts(lambda history, steps: None, series(), start=START, horizon=5, every=5)
    assert failed_count(forecasts) == len(forecasts) == 31
    assert {item.direction for item in to_signals(forecasts, RULES[1], horizon=5, source="x")} == {"flat"}
    assert failed_count(collect_forecasts(last_price, series(), start=START, horizon=5, every=5)) == 0


def test_choose_rule_ignores_rules_that_never_traded():
    assert choose_rule({"a": {"sharpe": None}, "b": {"sharpe": -1.0}}) == "b"


def test_symbols_must_share_sessions():
    with pytest.raises(SimPortfolioError, match="same sessions"):
        group_bars(series("AAPL") + series("MSFT")[:-1])
