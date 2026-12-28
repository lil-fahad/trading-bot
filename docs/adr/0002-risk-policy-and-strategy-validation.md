# ADR-0002: Risk policy and strategy validation gate

- **Status:** Proposed
- **Date:** 2026-12-28
- **Scope:** Paper simulation and offline research only

## Context

The paper engine modelled costs and gross exposure but had no stops, volatility sizing, or circuit breakers. Nothing in the repository tested whether a profitable backtest was better than luck.

## Decision

1. Add `sim_portfolio.RiskPolicy`, off by default. Without it, fills are unchanged.
2. Stops are observed at one close and filled at the next. Data is daily closes, so assuming a fill at the stop price would overstate results.
3. Add `strategy_lab`: three rule families, walk-forward selection, and three acceptance checks: deflated Sharpe probability, probability of backtest overfitting, and excess return over buy and hold at equal volatility.
4. The acceptance limits are constants in code, not options. Passing means "worth a paper trial", never "ready for real money".

## First result

Declared before the run: 6 rules, each with and without risk limits (12 trials), 6 bps per side, 20 US large caps, 1990-01-02 to 2022-12-28. **Rejected.**

| Out of sample, 1995-03 to 2022-12 | CAGR | Volatility | Sharpe | Max drawdown |
| --- | --- | --- | --- | --- |
| Walk-forward selection | 5.7% | 8.9% | 0.67 | 28.1% |
| Buy and hold, same symbols | 15.6% | 23.6% | 0.73 | 58.2% |

- Overfitting probability 0.59 against a limit of 0.20: past performance did not identify the better rule.
- Excess at equal volatility was -8.6% to +5.5% a year (95% interval), so no edge was shown.
- Risk limits lowered the maximum drawdown of the trend and moving-average rules from 22-29% to 15-19%, cost about 2 points of CAGR, and left Sharpe roughly unchanged. The default 20% drawdown halt never triggered in this run.

## Limits

- The 20 symbols survived to 2022, which flatters every long strategy and the benchmark.
- The dataset (packaged with `skfolio` 1.18.8) uses adjusted closes, so dividends are in the price. It is not committed here.
- Walk-forward stitching ignores the cost of switching between strategies.
- Consecutive positions in one symbol pay a full round trip instead of rolling.
- This data has now been used. Changing the rules and rerunning on it needs `--extra-trials`, or fresh data.
