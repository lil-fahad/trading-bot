# options-training-v1

> **Coverage note, 2026-12-29.** The archive follows expiries about 2, 4, 6, and 8 weeks out, so one-week holds mostly lost names with weekly expiries, which are the most traded ones. These results therefore lean towards less liquid names and overstate the cost of trading large ones. See [`options-liquid-v2.md`](options-liquid-v2.md).

Every figure is out of sample: models were refitted each year on earlier years only. Observed quotes, fees included.

**Champion on 2022-2025: trees_only_if_positive on credit spreads. Passes: no.**

## bought options

103132 trades, 75213 scored out of sample, 32.4% profitable.

| Ranking | 2022-2025 mean (95%) | 2026 mean (95%) | By year | Worst day |
| --- | --- | --- | --- | --- |
| all_candidates | -13.4% (-14.9% to -11.8%) | -14.5% (-17.0% to -12.2%) | 22: -13.2%, 23: -15.0%, 24: -11.1%, 25: -14.2%, 26: -14.5% | -46% |
| random | -12.5% (-15.2% to -9.7%) | -12.9% (-16.4% to -9.3%) | 22: -13.7%, 23: -13.3%, 24: -7.1%, 25: -15.8%, 26: -12.9% | -50% |
| momentum_20d | -13.1% (-17.1% to -9.0%) | -14.8% (-21.8% to -7.5%) | 22: -16.0%, 23: -11.5%, 24: -13.8%, 25: -11.1%, 26: -14.8% | -85% |
| reversal_5d | -13.2% (-16.9% to -9.4%) | -18.0% (-24.1% to -12.0%) | 22: -14.5%, 23: -18.2%, 24: -7.2%, 25: -12.6%, 26: -18.0% | -88% |
| cheap_volatility | -13.4% (-15.5% to -11.1%) | -12.0% (-15.6% to -8.4%) | 22: -13.7%, 23: -14.3%, 24: -12.2%, 25: -13.2%, 26: -12.0% | -61% |
| volume_surge | -12.5% (-14.8% to -10.1%) | -13.6% (-16.7% to -10.5%) | 22: -13.6%, 23: -13.4%, 24: -10.1%, 25: -12.7%, 26: -13.7% | -48% |
| rich_volatility | -12.3% (-14.6% to -10.0%) | -19.6% (-23.1% to -16.2%) | 22: -13.1%, 23: -12.7%, 24: -11.4%, 25: -12.0%, 26: -19.6% | -60% |
| ridge | -13.3% (-17.3% to -9.2%) | -10.3% (-16.2% to -3.8%) | 22: -17.8%, 23: -11.2%, 24: -10.6%, 25: -13.4%, 26: -10.3% | -72% |
| boosted_trees | -12.1% (-16.6% to -7.3%) | -9.8% (-17.1% to -2.2%) | 22: -15.1%, 23: -17.2%, 24: -11.3%, 25: -5.1%, 26: -9.8% | -81% |
| blend | -12.5% (-17.0% to -7.7%) | -9.7% (-15.4% to -3.7%) | 22: -16.2%, 23: -16.7%, 24: -10.4%, 25: -6.9%, 26: -9.7% | -76% |
| trees_only_if_positive | -8.6% (-12.6% to -4.6%) | +0.9% (-0.8% to +3.3%) | 22: -15.1%, 23: -6.6%, 24: -7.4%, 25: -5.4%, 26: +0.9% | -95% |

## credit spreads

68861 trades, 50588 scored out of sample, 30.0% profitable.

| Ranking | 2022-2025 mean (95%) | 2026 mean (95%) | By year | Worst day |
| --- | --- | --- | --- | --- |
| all_candidates | -13.7% (-15.0% to -12.5%) | -16.8% (-18.6% to -15.1%) | 22: -12.1%, 23: -14.6%, 24: -12.4%, 25: -15.5%, 26: -16.8% | -77% |
| random | -13.9% (-15.5% to -12.6%) | -17.6% (-19.8% to -15.4%) | 22: -12.5%, 23: -14.5%, 24: -13.2%, 25: -15.5%, 26: -17.6% | -75% |
| momentum_20d | -13.4% (-15.0% to -11.9%) | -16.9% (-19.6% to -14.3%) | 22: -11.6%, 23: -14.9%, 24: -11.2%, 25: -15.7%, 26: -16.9% | -73% |
| reversal_5d | -14.0% (-15.8% to -12.2%) | -16.5% (-18.7% to -14.3%) | 22: -11.5%, 23: -13.2%, 24: -14.1%, 25: -17.1%, 26: -16.5% | -81% |
| cheap_volatility | -13.1% (-14.6% to -11.8%) | -18.0% (-20.6% to -15.8%) | 22: -11.4%, 23: -14.2%, 24: -11.1%, 25: -15.6%, 26: -18.1% | -87% |
| volume_surge | -13.1% (-14.7% to -11.8%) | -17.1% (-19.0% to -15.2%) | 22: -11.1%, 23: -14.7%, 24: -11.5%, 25: -15.1%, 26: -17.1% | -87% |
| rich_volatility | -14.3% (-15.9% to -12.8%) | -16.0% (-17.9% to -14.1%) | 22: -12.7%, 23: -17.1%, 24: -11.8%, 25: -15.5%, 26: -16.0% | -93% |
| ridge | -10.5% (-12.2% to -8.9%) | -14.1% (-16.0% to -12.2%) | 22: -9.2%, 23: -11.6%, 24: -8.4%, 25: -12.7%, 26: -14.1% | -87% |
| boosted_trees | -10.3% (-12.4% to -8.5%) | -14.4% (-16.5% to -12.4%) | 22: -10.7%, 23: -10.9%, 24: -9.5%, 25: -10.1%, 26: -14.4% | -89% |
| blend | -9.9% (-11.8% to -8.2%) | -14.2% (-16.2% to -12.4%) | 22: -9.7%, 23: -11.4%, 24: -8.1%, 25: -10.3%, 26: -14.2% | -85% |
| trees_only_if_positive | -1.1% (-2.3% to -0.2%) | +0.0% (+0.0% to +0.0%) | 22: -4.3%, 23: +0.3%, 24: -0.0%, 25: -0.2%, 26: +0.0% | -76% |

Spread data counts: {"candidates": 196738, "unfilled": 93801, "exit_quote": 63266, "exit_estimated": 4538, "exit_untracked": 34076, "exit_vanished": 1057}

## How to read this

- Run: [52438108965](https://github.com/lil-fahad/trading-bot/actions/runs/52438108965). The trained models are in its `options-replay` artifact (`models.pkl`). They did not pass, so the bot does not load them.
- Returns are per five-to-eight-session trade. For spreads they are a share of the most the trade could lose.
- The best policy was to trade only when the model expected a profit. It mostly stayed out: that is why its 2026 result is near zero, not because it found winners.
- `trees_only_if_positive` on bought options reached +0.9% in 2026 with an interval that includes zero, after losing in each of the four years before. That is not evidence of an edge.
- Spreads cross four bid-ask gaps at the closing quote, which is often wide. How much of the loss is that cost was not measured separately.
- 93,801 of 196,738 spreads had no usable market on the opening day and 34,076 belonged to expiries the archive stopped following. They are left out.
