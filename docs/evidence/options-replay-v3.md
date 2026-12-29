# options-replay-v3

> **Coverage note, 2026-12-29.** The archive follows expiries about 2, 4, 6, and 8 weeks out, so one-week holds mostly lost names with weekly expiries, which are the most traded ones. These results therefore lean towards less liquid names and overstate the cost of trading large ones. See [`options-liquid-v2.md`](options-liquid-v2.md).

Observed end-of-day quotes: buy at the ask, sell at the bid, with fees. Paper only.

**Champion chosen on 2025: boosted_trees. Passes on 2026: no.**

| Period | First | Last | Decision days | Symbols | Contracts |
| --- | --- | --- | --- | --- | --- |
| train | 2020-01-13 | 2024-12-20 | 231 | 1517 | 85509 |
| validation | 2025-01-07 | 2025-12-22 | 48 | 938 | 12572 |
| test | 2026-01-07 | 2026-11-13 | 44 | 704 | 4707 |
| final | 2026-12-07 | 2026-12-14 | 2 | 65 | 92 |

## validation: net return per 5-session trade

| Ranking | Mean (95% interval) | Against all candidates | Wins | +100% or more |
| --- | --- | --- | --- | --- |
| all_candidates | -14.8% (-18.0% to -10.7%) |  | 29.6% | 4.9% |
| random | -14.0% (-19.3% to -8.4%) | +0.8% (-3.3% to +5.2%) | 29.7% | 5.3% |
| momentum_20d | -12.4% (-20.5% to -2.9%) | +2.4% (-4.2% to +9.4%) | 30.4% | 6.6% |
| reversal_5d | -13.2% (-19.2% to -7.2%) | +1.6% (-5.5% to +8.0%) | 29.7% | 5.8% |
| cheap_volatility | -14.0% (-18.9% to -8.4%) | +0.7% (-2.1% to +3.6%) | 29.6% | 5.6% |
| volume_surge | -14.0% (-18.7% to -8.3%) | +0.8% (-2.4% to +4.1%) | 29.2% | 5.5% |
| ridge | -14.4% (-21.1% to -7.8%) | +0.4% (-7.1% to +7.3%) | 29.7% | 4.9% |
| boosted_trees | -10.1% (-18.5% to -0.7%) | +4.7% (-2.6% to +12.1%) | 33.0% | 6.1% |

## test: net return per 5-session trade

| Ranking | Mean (95% interval) | Against all candidates | Wins | +100% or more |
| --- | --- | --- | --- | --- |
| all_candidates | -14.3% (-16.7% to -11.8%) |  | 31.6% | 4.3% |
| random | -12.7% (-17.1% to -7.6%) | +1.6% (-1.6% to +5.1%) | 31.9% | 5.3% |
| momentum_20d | -13.1% (-20.1% to -5.8%) | +1.1% (-5.3% to +7.8%) | 32.6% | 4.8% |
| reversal_5d | -18.9% (-24.9% to -12.4%) | -4.6% (-10.7% to +1.4%) | 28.5% | 3.0% |
| cheap_volatility | -11.8% (-15.6% to -7.9%) | +2.4% (-0.2% to +5.1%) | 33.9% | 4.8% |
| volume_surge | -13.5% (-16.6% to -10.2%) | +0.8% (-2.3% to +4.1%) | 32.2% | 4.3% |
| ridge | -9.2% (-15.7% to -2.2%) | +5.1% (-0.3% to +10.9%) | 33.3% | 5.4% |
| boosted_trees | -15.8% (-22.5% to -8.6%) | -1.6% (-7.8% to +4.6%) | 30.5% | 4.3% |

By side: Call -14.9% (-22.1% to -7.8%), Put -13.9% (-20.8% to -7.0%)
USD 500 account following boosted_trees: ends at 178.65 after 10 trades, max drawdown 64.3%, win rate 0.1, profit factor 0.011.

## final: net return per 5-session trade

| Ranking | Mean (95% interval) | Against all candidates | Wins | +100% or more |
| --- | --- | --- | --- | --- |
| all_candidates | -16.9% (-29.1% to -4.7%) |  | 38.0% | 6.5% |
| random | -9.2% (-14.9% to -3.4%) | +7.7% (+1.3% to +14.1%) | 35.0% | 7.5% |
| momentum_20d | -29.7% (-42.4% to -17.0%) | -12.8% (-13.3% to -12.3%) | 30.0% | 5.0% |
| reversal_5d | -17.9% (-28.6% to -7.2%) | -1.0% (-2.5% to +0.4%) | 30.0% | 5.0% |
| cheap_volatility | -12.1% (-22.1% to -2.0%) | +4.8% (+2.7% to +6.9%) | 32.5% | 7.5% |
| volume_surge | -15.0% (-32.7% to +2.7%) | +1.9% (-3.6% to +7.4%) | 37.5% | 7.5% |
| ridge | -37.9% (-45.8% to -30.0%) | -21.0% (-41.1% to -1.0%) | 15.0% | 5.0% |
| boosted_trees | +10.0% (-21.9% to +42.0%) | +26.9% (+7.2% to +46.7%) | 47.5% | 15.0% |

By side: Call -10.1% (-56.5% to +36.4%), Put -17.0% (-61.8% to +27.7%)
USD 500 account following boosted_trees: ends at 500.00 after 0 trades, max drawdown 0.0%, win rate None, profit factor None.

## How often contracts gained

| Period | >=50% | >=100% | >=200% | >=500% | >=1000% |
| --- | --- | --- | --- | --- | --- |
| train | 13.36% | 5.54% | 1.41% | 0.10% | 0.01% |
| validation | 11.19% | 4.92% | 1.46% | 0.09% | 0.01% |
| test | 11.28% | 4.33% | 1.13% | 0.08% | 0.00% |
| final | 16.30% | 6.52% | 1.09% | 0.00% | 0.00% |

Test exits with the contract's own quote: 93.2% of trades; all candidates on those alone: -14.2% (-16.6% to -11.7%).
Neighbour pricing checked on 94998 known bids: median 0.938 of the true bid, 80% within 0.743 to 1.023.

Forecasting +100% on test: Brier 0.0412 against 0.0416 for a constant.
Calibration (forecast -> observed): 2.0% -> 1.7%, 2.4% -> 2.1%, 2.7% -> 4.5%, 3.0% -> 3.2%, 3.4% -> 4.5%, 3.8% -> 4.7%, 4.4% -> 4.5%, 5.1% -> 4.9%, 6.3% -> 5.9%, 9.0% -> 7.4%

## How to read this

- **Real prices.** End-of-day bid and ask from the public DoltHub archive `post-no-preference/options`; 32 million rows read, about 1,500 symbols a day. [CI run 52272296544](https://github.com/lil-fahad/trading-bot/actions/runs/52272296544).
- **What it says.** Buying one-month options and holding five to eight sessions lost about 14% per trade after costs in 2026. No ranking, trained or simple, made money, and none beat the average contract with confidence.
- **Large winners exist but were not predictable.** 4.3% of 2026 contracts at least doubled. The forecast of which ones was barely better than quoting the average rate.
- **December 2026 means nothing yet.** It holds two decision days.

## Limits

- An earlier run (v2) valued missing exits wrongly and its 2026 numbers had been seen before v3. Only the measurement changed, but 2026 is no longer untouched.
- 80,777 of 234,888 candidates had no usable quote on the purchase day and 50,944 belonged to expiries the archive stopped following. They are left out. Those gaps follow the archive's sampling, but some bias cannot be ruled out.
- One observation a day, mostly three days a week before 2025. It says nothing about intraday or same-day trading.
- The archive has no volume or open interest, so fills are assumed at the quoted size for one contract.
- Chronos, TimesFM, and other foundation models were not tested on this data.
