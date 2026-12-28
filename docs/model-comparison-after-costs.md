# Model comparison after trading costs

Historical simulation only. No broker connection or orders. Not financial advice.

**No model qualifies for paper trading.** Random forest and XGBoost made money after costs but trailed buy and hold, and also trailed buying everything on the same schedule without a forecast.

## Results, 2020-10-16 to 2022-12-28

19 US stocks, equal weight, long only, 1 bp fee plus 5 bps slippage per side.

| | Net return | Return before costs | Sharpe | Max drawdown | Average invested |
|---|---:|---:|---:|---:|---:|
| Buy and hold | +63.0% | | 1.36 | 13.9% | about 100% |
| Always long, same schedule | +44.5% | +64.9% | 1.12 | 15.9% | 99% |
| XGBoost | +19.9% | +29.5% | 0.91 | 11.0% | 58% |
| Random forest | +18.5% | +28.3% | 0.84 | 13.6% | 60% |
| ARIMA | +2.0% | +2.7% | 0.38 | 3.2% | 5% |
| Naive last price (stays in cash) | 0.0% | 0.0% | n/a | 0.0% | 0% |

Yearly excess over buy and hold after scaling to the same volatility, with a 95% block-bootstrap interval: XGBoost -7.9% (-20.9% to +4.9%), random forest -9.1% (-23.1% to +4.9%), ARIMA -17.1% (-40.8% to +6.2%). The intervals include zero, so this shows no evidence of an edge rather than proof of a loss.

Changing the start day, the 0.2% threshold or the cost level did not lift any model above buy and hold.

## Method

- Act on a forecast gain of 0.2% or more, enter at the next close, hold and rebalance every 5 sessions. This was fixed in code before scoring.
- A model qualifies only with a net profit and a 95% lower bound above zero against both buy and hold and always long, at equal volatility.
- Forecasts come from the training run in fahad-sahm-personal-api PR 19, whose parameters were frozen before this period. Input SHA-256: `87121645aa3c1b56373b2bb179481a1167d55adcbd53115c8215482c70f56328`.

## Limits

- Prices are adjusted closes from the `skfolio` package's S&P 500 dataset and end in 2022. The symbols survived to 2022, which flatters every long strategy.
- The forecast ends 5 sessions after the signal, while the position runs from session 1 to session 6.
- The file has no forecast band, so the confidence filter in `run_real_market_backtest.py` could not be applied.
- Idle cash earns nothing. Taxes and market impact are not modelled.
- This period has now been used. Do not tune on it.

## Reproduce

```bash
pip install -r requirements-sim.txt
python scripts/score_saved_forecasts.py path/to/test-forecasts.csv
```

With access to Yahoo Finance and Hugging Face, the recent-period comparison (validation 2023-2024, held out from 2025, 24 symbols) is:

```bash
pip install -r requirements-sim.txt -r requirements-pretrained.txt -r requirements-market-data.txt statsmodels scikit-learn xgboost
python -m pretrained_forecast download --model chronos-bolt-tiny --cache-dir models/pretrained --device cpu
python scripts/compare_models_after_costs.py --sahm-src path/to/fahad-sahm-personal-api/src
```

The second command set has been run only on synthetic prices, without Chronos.
