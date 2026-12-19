# Multi-model research training

This package is isolated from the Telegram runtime. It downloads historical US daily bars, creates a pooled multi-symbol training panel, fits several supervised models, and writes an offline model bundle. It does not connect to a broker, place orders, or change the active forecast model.

## Default research universe

The default 24-symbol universe is AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD, JPM, XOM, UNH, COST, WMT, NFLX, ORCL, CRM, INTC, SPY, QQQ, IWM, DIA, TLT, and GLD. The default lookback is fifteen years of daily NYSE sessions. Each symbol must have at least 800 valid daily bars, strictly increasing dates, and complete NYSE-session coverage between its first and last bar. Symbols that fail validation are reported; at least 12 symbols must pass.

## Models

The supervised model zoo contains:

- Histogram Gradient Boosting classifier + regressor.
- Extra Trees classifier + regressor.
- Random Forest classifier + regressor.
- XGBoost classifier + regressor.
- LightGBM classifier + regressor.

The feature panel adds aligned SPY market-regime and relative-strength context (market returns, relative returns, market volatility, relative volatility, trend, and drawdown) to the causal price/volume features. SPY must be included in the training universe and is required at inference for bundles trained with market context.

The existing pretrained forecasting stack remains separate and includes Chronos-Bolt Tiny, TimesFM 2.5, and the optional Granite TTM adapter. The new supervised models learn pooled cross-asset features and five-session forward total returns; they do not fine-tune the foundation models' weights.

## Leakage controls

- All features are calculated from closes and volume available on or before the signal date.
- Targets are five-session forward total returns and include cash dividends; split-adjusted Yahoo closes are used.
- Train, validation, and test boundaries are global calendar-date boundaries across all symbols.
- Samples whose forward-label window crosses a train/validation or validation/test boundary are purged.
- Models fit on train only. Ensemble weights are chosen on validation only. Final test metrics are calculated once on the untouched test partition.
- Per-symbol sample weights prevent long-history tickers from dominating the pooled panel.
- Classifier blend weights use validation ROC AUC; reports include ROC AUC and selective-signal diagnostics at multiple confidence thresholds.
- Selective long-signal diagnostics deduct 12 bps round-trip costs before reporting mean net forward return.

The present-day ticker list has survivorship and selection bias. The daily close/volume panel does not include point-in-time fundamentals, intraday order-book data, or historical options chains. The resulting forecast metrics are not a costed strategy backtest and should not be interpreted as evidence of profitability.

## Run locally

```bash
python -m pip install -r requirements-research.txt
python -m research_models.train \\
  --years 15 \\
  --symbols AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO AMD JPM XOM UNH COST WMT NFLX ORCL CRM INTC SPY QQQ IWM DIA TLT GLD \\
  --horizon 5 \\
  --source yfinance \\
  --output artifacts/research-model-training
```

Artifacts include `model_bundle.joblib`, `training_report.json`, `training_report.md`, `data_manifest.json`, and validated per-symbol CSV files. The bundle is research-only and is not loaded by the running bot. The GitHub Actions workflow runs on updates to this research package on the isolated development branch or can be started manually from the Actions tab.
