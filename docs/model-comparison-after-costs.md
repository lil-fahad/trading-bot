# Model comparison after trading costs

Historical simulation only. No broker connection or orders. Not financial advice.

**No model passed the gate, and none is proven to beat buy and hold.** The PR 24 ensemble came closest and is worth a forward paper trial. Every other model trailed buy and hold.

Costs are 1 bp fee plus 5 bps slippage per side. Portfolios are equal weight and long only.

## Recent period, 2025-01-01 to 2026-12-24

24 US symbols, Yahoo prices. The signal rule was chosen on 2023-2024.

| | Net return | Sharpe | Max drawdown | Average invested | Yearly excess over buy and hold at equal volatility (95%) |
|---|---:|---:|---:|---:|---:|
| Buy and hold | +37.1% | 0.79 | 22.1% | about 100% | |
| Always long, same schedule | +23.3% | 0.63 | 21.1% | 99% | -3.9% (-14.4% to +6.1%) |
| Momentum, 63 sessions | +8.7% | 0.46 | 11.3% | 56% | -7.9% (-26.3% to +11.4%) |
| Naive last price (stays in cash) | 0.0% | n/a | 0.0% | 0% | n/a |
| PR 24 ensemble | +29.9% | 1.36 | 9.1% | 39% | +13.4% (-10.1% to +40.8%) |
| Chronos-Bolt Tiny | +13.3% | 0.47 | 17.1% | 72% | -7.7% (-24.2% to +7.0%) |
| Random forest | +11.4% | 0.53 | 15.4% | 59% | -6.2% (-22.5% to +9.7%) |
| XGBoost | +7.6% | 0.55 | 9.2% | 23% | -5.9% (-23.0% to +11.9%) |
| ARIMA (2 failed fits) | +3.3% | 0.68 | 2.8% | 5% | -2.6% (-31.8% to +26.4%) |

The gate was fixed before scoring: a net profit, and a 95% lower bound above zero against both buy and hold and always long, at equal volatility.

## Ensemble stress test

Exploratory, written after seeing the first score.

- **Start day matters a lot.** Starting the 5-session cycle on different days gives a Sharpe from 0.60 to 2.02 and a return from +11.1% to +49.7%.
- **Averaged over all five start days:** +29.4%, Sharpe 1.56, max drawdown 7.2%. Yearly excess over buy and hold at equal volatility is +18.3% (-4.1% to +41.7%), so zero is still inside the range.
- **Timing:** none of 200 versions with the weeks shuffled reached that Sharpe. Their average was 0.53.
- **Against this:** it was the best of five models tested, its direction accuracy on its own test period was 53.0% against 53.2% for always guessing up, and two years is a short sample.

## Older saved forecasts

Forecasts from fahad-sahm-personal-api PR 19, with parameters frozen before each period.

| | 2020-10-16 to 2022-12-28, 19 stocks | 2022-12-30 to 2026-12-24, 20 stocks |
|---|---:|---:|
| Buy and hold | +63.0% | +128.7% |
| Always long, same schedule | +44.5% | +63.4% |
| XGBoost | +19.9% | +40.0% |
| Random forest | +18.5% | +37.8% |
| ARIMA | +2.0% | +8.0% |
| Naive | 0.0% | 0.0% |

At equal volatility every model trailed buy and hold in both periods.

## Limits

- The symbols are today's large companies, which flatters every long strategy and the benchmark.
- 2025 onwards has now been used. Do not tune on it.
- Idle cash earns nothing. Taxes and market impact are not modelled.
- Chronos-Bolt weights were published in November 2024, so its 2023-2024 validation scores may include data it was trained on.
- The ensemble was retrained here from PR 24 code. Its training data ends in 2022 and its blend weights use data to September 2024.
- Saved forecasts end 5 sessions after the signal, while positions run from session 1 to session 6. They have no band, so the confidence filter in `run_real_market_backtest.py` could not be applied.

## Reproduce

```bash
pip install -r requirements-sim.txt -r requirements-pretrained.txt -r requirements-market-data.txt statsmodels scikit-learn xgboost lightgbm joblib
# PR24 = checkout of trading-bot PR 24, SAHM = checkout of fahad-sahm-personal-api PR 9
python -m pretrained_forecast download --model chronos-bolt-tiny --cache-dir models/pretrained --device cpu
OUT=artifacts/model-comparison; TRAIN=$PWD/artifacts/ensemble
python scripts/compare_models_after_costs.py --sahm-src $SAHM/src --output $OUT --end-date 2026-12-28
(cd $PR24 && python -m research_models.train --output $TRAIN)
python scripts/export_research_forecasts.py --research-src $PR24 --training-output $TRAIN --comparison-output $OUT
python scripts/compare_models_after_costs.py --models chronos-bolt-tiny arima random_forest xgboost research_ensemble --sahm-src $SAHM/src --output $OUT --end-date 2026-12-28
python scripts/stress_test_ensemble.py --research-src $PR24 --training-output $TRAIN --comparison-output $OUT
python scripts/score_saved_forecasts.py path/to/test-forecasts.csv
```

## Paper trial

`scripts/paper_trade_ensemble.py` runs once after each NYSE close with simulated fills. It rebalances one fifth of the book each session, never backfills missed forecasts, pins the model by SHA-256, and stops if Yahoo restates old closes after a split. The same daily setup backtests to a Sharpe of 1.56 on 2025-2026.

```bash
python scripts/paper_trade_ensemble.py --research-src $PR24 --bundle model_bundle.joblib \
  --bundle-sha256 8327d5645520814137756908be564d541251ddfdfb11ba1cf10b5a2f0dc295d7 --ledger paper.sqlite3
```
