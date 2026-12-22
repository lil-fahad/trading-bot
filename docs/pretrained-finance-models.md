# Finance-native pretrained model research

This package is isolated from order generation. Importing it does not download weights,
connect to a broker, or place orders.

## Candidate selection

| Candidate | Domain | Published cutoff | Parameters / weights | Status |
| --- | --- | --- | --- | --- |
| FinText Chronos Small US 2023 | US daily excess returns | 2023 | 46.2M / ~185 MB | Chronos return adapter |
| FinText TimesFM 20M US 2023 | US daily excess returns | 2023 | 19.8M | Registry only; inference adapter pending API validation |
| Amazon Chronos-3 Tiny | General time series | Verify training-data card | 24.7M / ~49.5 MB | Chronos adapter |
| Amazon Chronos-3 Small | General time series | Verify training-data card | ~311 MB | Chronos adapter |
| IBM Granite TTM R2 | General multivariate time series | Not established here | Not stated | Existing project adapter |

FinText models are finance-native and report training on US daily excess returns from 1990
through 2023. Chronos Small is the first runtime candidate because the documented Chronos
pipeline interface can produce sampled forecasts. TimesFM 20M remains a high-priority
challenger, but is intentionally not exposed as runnable until its Transformers output and
forecasting contract are verified against the installed library version.

Chronos-3 is a general-purpose comparison, not a finance-native replacement. Its training
data cutoff must be audited from its training-data documentation before defining a clean
holdout. Do not infer that newer or larger means better.

## Data contract

FinText candidates were trained on excess returns, not raw price levels. The package therefore
accepts daily simple returns and refuses to silently feed closing-price levels to these models.
Use prices_to_excess_returns on split-adjusted closes with a date-aligned risk-free return series.
Do not substitute raw stock returns for excess returns. The model output is a forecast of its
trained return target; do not represent it as total-return price forecast without explicitly
accounting for the risk-free or benchmark component used to define excess returns.

The initial evaluator uses non-overlapping forecast origins by default and compares the model
against a zero-return baseline for regression metrics. Directional scoring treats zero forecasts
as abstentions rather than bearish calls, reports selective accuracy and directional coverage,
adds balanced directional accuracy, and includes explicit always-positive and always-negative
baselines. A zero-return forecast is not a valid directional classifier. It reports forecast
metrics only; it is not a portfolio backtest and does not establish tradable alpha.

## Immutable model revisions

The first online load resolves the model repository's current revision to a full 40-character
commit SHA and persists it to models/pretrained/finance/finance-model-lock.json. Subsequent
loads use that immutable revision. Offline loading fails closed if the lock is missing.
Never change this to a mutable main revision.

## Install and use

Install only in a dedicated research environment:

    python -m pip install -r requirements-finance-models.txt
    python -m pytest -q tests/test_pretrained_finance.py

Example after the immutable revision has been resolved online once:

    from pretrained_finance.chronos_adapter import ChronosReturnPredictor
    from pretrained_finance.data import prices_to_simple_returns
    from pretrained_finance.evaluation import evaluate_walk_forward

    daily_returns = prices_to_excess_returns(split_adjusted_closes, aligned_daily_risk_free_returns)
    predictor = ChronosReturnPredictor(
        "fintext-chronos-small-us-2023",
        cache_dir="models/pretrained/finance",
        local_files_only=False,
    )
    report = evaluate_walk_forward(
        daily_returns, horizon=5, min_context=512, start_index=holdout_start_index, predictor=predictor,
    )

## Acceptance gates

1. Validate model card, license, exact revision, and file hashes before use.
2. Keep 2024–2026 as a chronological holdout for the 2023 FinText checkpoints.
3. Compare against zero-return, existing XGBoost/LightGBM, and existing pretrained models.
4. Report MAE, RMSE, directional accuracy, calibration where available, and per-symbol dispersion.
5. Report paired 95% MAE-improvement confidence intervals using a bootstrap over forecast-origin date clusters, keeping all same-date cross-symbol observations together.
6. Run a portfolio-level backtest with next-session entry, realistic costs, concurrency and
   position limits before considering signal integration.
7. Do not merge, deploy, connect a broker, or send orders as part of this research package.
