import json
import math
import random
from datetime import date
from decimal import Decimal as D

import pytest

from sim_portfolio import PriceBar, SimPortfolioError, load_signals_csv
from sim_portfolio.market import nyse_sessions
from strategy_lab import (
    MovingAverageStrategy,
    PullbackStrategy,
    RuleForecaster,
    TrendEnsembleStrategy,
    block_bootstrap_mean,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
    walk_forward_select,
)
from strategy_lab.__main__ import main
from strategy_lab.research import evaluate, render_markdown
from strategy_lab.strategies import session_ordinal
from strategy_lab.validation import expected_max_sharpe

DAYS = nyse_sessions(date(2018, 1, 2), date(2023, 12, 29))


def noise(count, mean=0.0, sigma=0.01, seed=1):
    rng = random.Random(seed)
    return [rng.gauss(mean, sigma) for _ in range(count)]


def walk(symbol, count, mean=0.0, seed=1, days=DAYS):
    price, out = 100.0, []
    for day, change in zip(days, noise(count, mean, seed=seed)):
        price *= math.exp(change)
        out.append(PriceBar(day, D(f"{price:.4f}"), symbol))
    return out


def test_rules_follow_their_definitions():
    rising = [100 * 1.001**index * (1.002 if index % 2 else 1) for index in range(300)]
    falling = rising[::-1]
    for rule in (TrendEnsembleStrategy(), MovingAverageStrategy()):
        assert rule.is_long(rising) and not rule.is_long(falling)
        assert not rule.is_long([100.0] * 300)
    dip = [*rising, rising[-1] * 0.99, rising[-1] * 0.98]
    assert PullbackStrategy().is_long(dip)
    assert not PullbackStrategy().is_long([*rising, rising[-1] * 1.01, rising[-1] * 1.02])
    assert not PullbackStrategy().is_long([*falling, falling[-1] * 0.99, falling[-1] * 0.98])


def test_forecast_depends_only_on_the_supplied_prefix_and_not_on_file_start():
    series = walk("AAPL", 400)
    rule = RuleForecaster(MovingAverageStrategy(50), horizon=5)
    for end in range(300, 400):
        assert rule.forecast("AAPL", series[:end]) == rule.forecast("AAPL", series[100:end])


def test_sessions_are_counted_across_years():
    assert [session_ordinal(day) for day in DAYS] == list(range(session_ordinal(DAYS[0]), session_ordinal(DAYS[-1]) + 1))
    with pytest.raises(SimPortfolioError):
        session_ordinal(date(2024, 1, 6))


def test_probabilistic_sharpe_matches_the_normal_closed_form():
    # Symmetric two-point returns: skew 0, kurtosis 1 around the mean, so the variance term is 1.
    returns = [0.011, -0.009] * 200
    observed = 0.001 / (0.01 * math.sqrt(400 / 399))
    expected = 0.5 * (1 + math.erf(observed * math.sqrt(399) / math.sqrt(2)))
    assert probabilistic_sharpe_ratio(returns) == pytest.approx(expected, abs=1e-9)


def test_more_trials_raise_the_hurdle():
    returns = noise(1000, 0.0006)
    sharpes = [0.01, 0.03, 0.05, -0.01]
    assert expected_max_sharpe(sharpes, 100) > expected_max_sharpe(sharpes, 4) > 0
    assert deflated_sharpe_ratio(returns, sharpes, 100) < deflated_sharpe_ratio(returns, sharpes) < probabilistic_sharpe_ratio(returns)


def test_expected_maximum_agrees_with_simulation():
    rng = random.Random(3)
    average = sum(max(rng.gauss(0, 1) for _ in range(50)) for _ in range(4000)) / 4000
    unit = [math.sqrt(0.5), -math.sqrt(0.5)]  # sample standard deviation 1
    assert expected_max_sharpe(unit, 50) == pytest.approx(average, abs=0.06)


def test_overfitting_probability_separates_skill_from_noise():
    luck = [
        probability_of_backtest_overfitting({str(i): noise(500, seed=100 * run + i) for i in range(8)}, blocks=8)
        for run in range(12)
    ]
    assert 0.35 < sum(luck) / len(luck) < 0.65
    skill = {str(i): noise(500, seed=i) for i in range(8)}
    skill["edge"] = noise(500, mean=0.003, seed=99)
    assert probability_of_backtest_overfitting(skill, blocks=8) < 0.05
    same = noise(200)
    assert probability_of_backtest_overfitting({"a": same, "b": same}, blocks=8) == 0.5


def test_bootstrap_is_deterministic_and_covers_the_mean():
    values = noise(1000, 0.002)
    first = block_bootstrap_mean(values)
    assert first == block_bootstrap_mean(values)
    assert 0 < first["low"] < first["mean"] < first["high"]


def test_walk_forward_choice_ignores_the_future():
    good_then_bad = noise(100, 0.01) + noise(100, -0.01, seed=2)
    bad_then_good = noise(100, -0.01, seed=3) + noise(100, 0.01, seed=4)
    result = walk_forward_select({"a": good_then_bad, "b": bad_then_good}, train=80, test=60, gap=20)
    assert result["picks"][0] == {"start": 100, "stop": 160, "strategy": "a"}
    assert result["returns"][:60] == good_then_bad[100:160]
    assert result["first"] == 100 and len(result["returns"]) == 100


def test_random_walks_are_rejected():
    prices = walk("AAPL", 900, seed=11) + walk("MSFT", 900, seed=12)
    report = evaluate(prices, train_sessions=400, test_sessions=200)
    assert report["verdict"] == "rejected"
    assert len(report["trials"]) == report["trial_count_for_deflation"] == 12
    assert report["out_of_sample"]["end"] == prices[-1].date.isoformat()
    assert "Verdict: rejected" in render_markdown(report)


def test_misaligned_symbols_are_refused():
    with pytest.raises(SimPortfolioError, match="same sessions"):
        evaluate(walk("AAPL", 900) + walk("MSFT", 899))


def test_cli_validates_and_writes_signals_the_ledger_can_read(tmp_path, capsys):
    paths = []
    for seed, symbol in enumerate(("AAPL", "MSFT")):
        path = tmp_path / f"{symbol}.csv"
        path.write_text("date,close,symbol\n" + "".join(f"{b.date},{b.close},{symbol}\n" for b in walk(symbol, 620, 0.001, seed)))
        paths.append(str(path))
    out = tmp_path / "out"
    assert main(["validate", "--prices", *paths, "--output", str(out), "--train-years", "1"]) == 0
    assert json.loads((out / "validation.json").read_text())["symbols"] == ["AAPL", "MSFT"]
    assert main(["validate", "--prices", *paths, "--output", str(out), "--train-years", "9"]) == 2

    rule = RuleForecaster(MovingAverageStrategy(), horizon=21)
    end = next(i for i in range(619, 0, -1) if session_ordinal(DAYS[i]) % 21 == 0)
    for path in paths:
        lines = open(path).read().splitlines()
        open(path, "w").write("\n".join(lines[: end + 2]) + "\n")
    target = tmp_path / "signals.csv"
    assert main(["signals", "--prices", *paths, "--strategy", rule.source, "--output", str(target)]) == 0
    assert [signal.symbol for signal in load_signals_csv(target)] == ["AAPL", "MSFT"]
