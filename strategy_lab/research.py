"""Run a fixed set of strategies through the paper engine and judge the result."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace
from datetime import date
from decimal import Decimal
from typing import Callable, Sequence

from sim_portfolio import PriceBar, RiskPolicy, SimConfig, SimPortfolioError, signals_from_forecaster
from sim_portfolio.engine import simulate
from sim_portfolio.metrics import max_drawdown

from .strategies import MovingAverageStrategy, PullbackStrategy, RuleForecaster, TrendEnsembleStrategy
from .validation import (
    block_bootstrap_mean,
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
    sharpe,
    walk_forward_select,
)

SESSIONS = 252
DEFAULT_RISK = RiskPolicy(
    stop_loss=Decimal("0.15"),
    target_volatility=Decimal("0.25"),
    max_drawdown=Decimal("0.20"),
    drawdown_cooldown_sessions=21,
)
# Acceptance limits. Fixed here, before results are seen, and not CLI options.
MIN_DEFLATED_SHARPE = 0.95
MAX_OVERFIT_PROBABILITY = 0.20


def default_forecasters() -> list[RuleForecaster]:
    """The declared grid. Adding a row raises the deflated-Sharpe hurdle for all."""

    return [
        RuleForecaster(TrendEnsembleStrategy(), horizon=21),
        RuleForecaster(TrendEnsembleStrategy(), horizon=63),
        RuleForecaster(MovingAverageStrategy(), horizon=21),
        RuleForecaster(MovingAverageStrategy(), horizon=63),
        RuleForecaster(PullbackStrategy(), horizon=5),
        RuleForecaster(PullbackStrategy(), horizon=10),
    ]


def aligned_panel(bars: Sequence[PriceBar]) -> tuple[list[str], list[date]]:
    """Require every symbol on every session; a silent gap would bias the comparison."""

    by_symbol: dict[str, set[date]] = defaultdict(set)
    for bar in bars:
        by_symbol[bar.symbol].add(bar.date)
    if not by_symbol:
        raise SimPortfolioError("No prices were supplied.")
    reference = next(iter(by_symbol.values()))
    for symbol, days in by_symbol.items():
        if days != reference:
            raise SimPortfolioError(f"{symbol} does not cover the same sessions as the other symbols.")
    return sorted(by_symbol), sorted(reference)


def evaluate(
    bars: Sequence[PriceBar],
    *,
    config: SimConfig | None = None,
    risk: RiskPolicy | None = DEFAULT_RISK,
    forecasters: Sequence[RuleForecaster] | None = None,
    train_sessions: int = 5 * SESSIONS,
    test_sessions: int = SESSIONS,
    extra_trials: int = 0,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Backtest the grid, select walk-forward, and return a report with a verdict."""

    symbols, days = aligned_panel(bars)
    if extra_trials < 0:
        raise SimPortfolioError("extra_trials cannot be negative.")
    config = config or SimConfig(fraction=(Decimal("1") / len(symbols)).quantize(Decimal("0.0001"), rounding="ROUND_DOWN"))
    if config.risk is not None:
        raise SimPortfolioError("Pass the risk policy through risk=, not inside config.")
    rules = list(default_forecasters() if forecasters is None else forecasters)
    policies = {"plain": None} if risk is None else {"plain": None, "risk": risk}
    gap = max(rule.horizon for rule in rules) + 1
    if len(days) < train_sessions + gap + test_sessions + 1:
        raise SimPortfolioError(
            f"Validation needs at least {train_sessions + gap + test_sessions + 1} sessions; got {len(days)}."
        )

    returns: dict[str, list[float]] = {}
    trials: list[dict] = []
    benchmark: list[Decimal] = []
    for rule in rules:
        signals = [
            replace(signal, signal_id=f"{signal.symbol}-{signal.as_of.isoformat()}")
            for signal in signals_from_forecaster(rule, bars)
        ]
        for label, policy in policies.items():
            name = f"{rule.source}:{label}"
            result = simulate(replace(config, risk=policy), list(bars), signals)
            if len(result.marks) != len(days):
                raise SimPortfolioError(f"{name} produced no usable equity curve.")
            equity = [mark.equity for mark in result.marks]
            benchmark = [mark.benchmark_equity for mark in result.marks]
            returns[name] = simple_returns(equity)
            trials.append({
                "strategy": name,
                **performance(returns[name]),
                "closed_trades": sum(lot.status == "closed" for lot in result.lots),
                "average_exposure": round(
                    sum(float(mark.gross / mark.equity) for mark in result.marks) / len(result.marks), 4
                ),
            })
            if progress:
                progress(name)

    report = judge(
        returns, simple_returns(benchmark), days,
        train=train_sessions, test=test_sessions, gap=gap, extra_trials=extra_trials,
    )
    report.update(
        symbols=symbols,
        trials=trials,
        costs_note=f"{format(config.fee_bps + config.slippage_bps, 'f')} bps cost per side",
        risk_policy=None if risk is None else risk.to_dict(),
    )
    return report


def judge(
    returns: dict[str, list[float]],
    bench: Sequence[float],
    days: Sequence[date],
    *,
    train: int = 5 * SESSIONS,
    test: int = SESSIONS,
    gap: int = 0,
    extra_trials: int = 0,
) -> dict:
    """Select walk-forward among daily return series and test the result against luck.

    ``returns`` must hold every configuration tried, one value per session
    after the first. ``bench`` is the passive alternative over the same days.
    """

    if len(bench) != len(days) - 1 or any(len(values) != len(bench) for values in returns.values()):
        raise SimPortfolioError("Returns, benchmark, and dates do not line up.")
    selected = walk_forward_select(returns, train=train, test=test, gap=gap)
    out_of_sample: list[float] = selected["returns"]
    bench_oos = bench[selected["first"]:]
    trial_sharpes = [sharpe(values[selected["first"]:]) for values in returns.values()]
    trial_count = len(returns) + extra_trials
    deflated = deflated_sharpe_ratio(out_of_sample, trial_sharpes, trial_count)
    overfit = probability_of_backtest_overfitting(returns)
    # Compare at equal volatility: a half-invested strategy should not win or
    # lose merely because it held more cash than the benchmark.
    own_volatility = _volatility(out_of_sample)
    scale = _volatility(bench_oos) / own_volatility if own_volatility else 0.0
    excess = block_bootstrap_mean([left * scale - right for left, right in zip(out_of_sample, bench_oos)])
    checks = {
        "deflated_sharpe": deflated >= MIN_DEFLATED_SHARPE,
        "overfit_probability": overfit <= MAX_OVERFIT_PROBABILITY,
        "beats_benchmark_at_equal_risk": excess["low"] > 0,
    }
    return {
        "disclaimer": "Historical simulation only. No broker connection or orders. Not financial advice.",
        "data_start": days[0].isoformat(),
        "data_end": days[-1].isoformat(),
        "sessions": len(days),
        "trial_count_for_deflation": trial_count,
        "out_of_sample": {
            "start": days[selected["first"] + 1].isoformat(),
            "end": days[-1].isoformat(),
            "selected": performance(out_of_sample),
            "benchmark": performance(bench_oos),
            "picks": [
                {
                    "start": days[pick["start"] + 1].isoformat(),
                    "end": days[pick["stop"]].isoformat(),
                    "strategy": pick["strategy"],
                }
                for pick in selected["picks"]
            ],
        },
        "deflated_sharpe_probability": round(deflated, 4),
        "overfit_probability": round(overfit, 4),
        "annual_excess_at_equal_volatility": {key: round(value * SESSIONS, 4) for key, value in excess.items()},
        "checks": checks,
        "verdict": "eligible_for_paper_trial" if all(checks.values()) else "rejected",
    }


def simple_returns(equity: Sequence[Decimal | float]) -> list[float]:
    return [float(current / previous) - 1.0 for previous, current in zip(equity, equity[1:])]


def _volatility(returns: Sequence[float]) -> float:
    mean = sum(returns) / len(returns)
    return math.sqrt(sum((value - mean) ** 2 for value in returns) / len(returns))


def performance(returns: Sequence[float]) -> dict:
    curve = [1.0]
    for value in returns:
        curve.append(curve[-1] * (1.0 + value))
    return {
        "cagr": round(curve[-1] ** (SESSIONS / len(returns)) - 1.0, 4),
        "volatility": round(_volatility(returns) * math.sqrt(SESSIONS), 4),
        "sharpe": round(sharpe(returns) * math.sqrt(SESSIONS), 4),
        "max_drawdown": round(float(max_drawdown([Decimal(repr(value)) for value in curve])), 4),
    }


def render_markdown(report: dict) -> str:
    """Compact report for a person deciding whether to paper trade this."""

    oos = report["out_of_sample"]
    excess = report["annual_excess_at_equal_volatility"]
    lines = [
        "# Strategy validation",
        "",
        report["disclaimer"],
        "",
        f"**Verdict: {report['verdict'].replace('_', ' ')}**",
        "",
        "| Check | Result | Limit | Pass |",
        "| --- | --- | --- | --- |",
        f"| Deflated Sharpe probability | {report['deflated_sharpe_probability']:.2f} | >= {MIN_DEFLATED_SHARPE:.2f} | {_mark(report, 'deflated_sharpe')} |",
        f"| Probability of overfitting | {report['overfit_probability']:.2f} | <= {MAX_OVERFIT_PROBABILITY:.2f} | {_mark(report, 'overfit_probability')} |",
        f"| Annual excess at equal volatility, 95% interval | {excess['low']:+.1%} to {excess['high']:+.1%} | above 0 | {_mark(report, 'beats_benchmark_at_equal_risk')} |",
        "",
        f"## Out of sample, {oos['start']} to {oos['end']}",
        "",
        "| | CAGR | Volatility | Sharpe | Max drawdown |",
        "| --- | --- | --- | --- | --- |",
        _row("Walk-forward selection", oos["selected"]),
        _row("Buy and hold, same symbols", oos["benchmark"]),
        "",
        f"## All trials, {report['data_start']} to {report['data_end']}",
        "",
        "| | CAGR | Volatility | Sharpe | Max drawdown |",
        "| --- | --- | --- | --- | --- |",
        *(_row(row["strategy"], row) for row in report["trials"]),
        "",
        f"Symbols: {len(report['symbols'])}, {report['sessions']} sessions, "
        f"{report['costs_note']}. "
        f"Deflation counts {report['trial_count_for_deflation']} trials.",
        "",
    ]
    return "\n".join(lines)


def _mark(report: dict, key: str) -> str:
    return "yes" if report["checks"][key] else "no"


def _row(label: str, row: dict) -> str:
    return f"| {label} | {row['cagr']:.1%} | {row['volatility']:.1%} | {row['sharpe']:.2f} | {row['max_drawdown']:.1%} |"
