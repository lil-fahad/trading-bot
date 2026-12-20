from __future__ import annotations
import json
import pytest
from pretrained_finance.data import prices_to_simple_returns, prices_to_excess_returns, compound_returns
from pretrained_finance.evaluation import evaluate_walk_forward, direction_metrics
from pretrained_finance.registry import MODEL_REGISTRY, get_model, list_models
from pretrained_finance.chronos_adapter import FinanceModelError, resolve_revision, ChronosReturnPredictor

def test_registry_prioritizes_finance_native_models_and_tracks_adapter_status():
    candidates = list_models(finance_native=True)
    assert {item.key for item in candidates} == {
        "fintext-chronos-small-us-2023", "fintext-timesfm-20m-us-2023"
    }
    assert get_model("fintext-chronos-small-us-2023").adapter_status == "implemented"
    assert get_model("fintext-timesfm-20m-us-2023").adapter_status == "metadata-only"

def test_price_to_simple_returns_is_exact():
    assert prices_to_simple_returns([100, 110, 99]) == pytest.approx([0.10, -0.10])

def test_compound_returns_matches_holding_period_return():
    assert compound_returns([0.10, -0.10]) == pytest.approx(-0.01)

def test_finance_evaluator_uses_non_overlapping_origins_and_zero_baseline():
    values = [0.001, -0.001, 0.002, 0.0] * 8
    result = evaluate_walk_forward(values, horizon=4, min_context=8,
                                   predictor=lambda context, horizon: [0.0] * horizon)
    assert result["n"] == 6
    assert result["overlap_policy"] == "non-overlapping"
    assert result["mae"] == pytest.approx(result["zero_baseline_mae"])

def test_finance_evaluator_rejects_wrong_prediction_horizon():
    with pytest.raises(ValueError, match="wrong forecast horizon"):
        evaluate_walk_forward([0.01] * 20, horizon=3, min_context=5,
                              predictor=lambda context, horizon: [0.01])

def test_revision_lock_requires_full_immutable_sha_offline(tmp_path):
    with pytest.raises(FinanceModelError, match="No immutable revision"):
        resolve_revision("FinText/Chronos_Small_2023_US", cache_dir=tmp_path, local_files_only=True)
    (tmp_path / "finance-model-lock.json").write_text(
        json.dumps({"FinText/Chronos_Small_2023_US": "a" * 40}), encoding="utf-8"
    )
    assert resolve_revision("FinText/Chronos_Small_2023_US", cache_dir=tmp_path, local_files_only=True) == "a" * 40

def test_timesfm_fintext_is_not_silently_loaded_without_validated_adapter():
    with pytest.raises(FinanceModelError, match="does not have a validated runtime adapter"):
        ChronosReturnPredictor("fintext-timesfm-20m-us-2023")

def test_registry_has_only_approved_licenses():
    assert all(item.license == "apache-2.0" for item in MODEL_REGISTRY.values())

def test_finance_evaluator_can_start_on_explicit_holdout_index():
    values = [0.001] * 30
    result = evaluate_walk_forward(
        values, horizon=5, min_context=10, start_index=20,
        predictor=lambda context, horizon: [0.001] * horizon,
    )
    assert [row["origin"] for row in result["rows"]] == [20, 25]

def test_prices_to_excess_returns_uses_aligned_risk_free_series():
    result = prices_to_excess_returns([100, 110, 121], [0.01, 0.01])
    assert result == pytest.approx([(1.10 / 1.01) - 1, (1.10 / 1.01) - 1])

def test_prices_to_excess_returns_rejects_misaligned_risk_free_series():
    with pytest.raises(ValueError, match="align one-for-one"):
        prices_to_excess_returns([100, 101, 102], [0.001])


def test_chronos_adapter_batches_equal_length_contexts(monkeypatch):
    import sys
    from types import SimpleNamespace
    from pretrained_finance.chronos_adapter import ChronosReturnPredictor

    class FakeOutput:
        def __init__(self, rows):
            self.rows = rows
        def detach(self):
            return self
        def cpu(self):
            return self
        def tolist(self):
            return self.rows

    class FakeSamples:
        ndim = 3
        def __init__(self, rows):
            self.rows = rows
        def median(self, dim):
            assert dim == 1
            return SimpleNamespace(values=FakeOutput(self.rows))

    class FakeBatch:
        def __init__(self, rows):
            self.rows = rows
            self.shape = (len(rows), len(rows[0]))
        def __len__(self):
            return len(self.rows)

    class FakePipeline:
        def __init__(self):
            self.batch_sizes = []
            self.sample_counts = []
        def predict(self, context, prediction_length, num_samples):
            self.batch_sizes.append(len(context))
            self.sample_counts.append(num_samples)
            rows = [[row[-1]] * prediction_length for row in context.rows]
            return FakeSamples(rows)

    monkeypatch.setitem(
        sys.modules, "torch",
        SimpleNamespace(float32="float32", tensor=lambda rows, dtype: FakeBatch(rows)),
    )
    pipeline = FakePipeline()
    predictor = ChronosReturnPredictor("fintext-chronos-small-us-2023", pipeline=pipeline)
    contexts = [[0.001 * (i + 1)] * 8 for i in range(5)]
    progress = []
    result = predictor.predict_many(
        contexts, 3, batch_size=2, num_samples=25,
        progress_callback=lambda completed, total: progress.append((completed, total)),
    )

    assert pipeline.batch_sizes == [2, 2, 1]
    assert pipeline.sample_counts == [25, 25, 25]
    assert progress == [(2, 5), (4, 5), (5, 5)]
    assert len(result) == 5
    assert result[0] == pytest.approx([0.001, 0.001, 0.001])
    assert result[-1] == pytest.approx([0.005, 0.005, 0.005])

def test_fintext_risk_free_loader_skips_nan_yahoo_rows(monkeypatch):
    import sys
    from datetime import date, timedelta
    from types import SimpleNamespace
    from pretrained_finance.risk_free import fetch_risk_free

    class FakeFrame:
        empty = False
        def iterrows(self):
            start = date(2024, 1, 1)
            for index in range(101):
                yield start + timedelta(days=index), {"Close": 4.5}
            yield start + timedelta(days=102), {"Close": float("nan")}

    class FakeTicker:
        def history(self, **kwargs):
            return FakeFrame()

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=lambda symbol: FakeTicker()))
    result = fetch_risk_free(date(2024, 1, 1), date(2024, 6, 1))
    assert len(result) == 101
    assert all(value > 0 for value in result.values())


def test_fintext_risk_free_loader_accepts_valid_negative_yield(monkeypatch):
    import sys
    from datetime import date, timedelta
    from types import SimpleNamespace
    from pretrained_finance.risk_free import fetch_risk_free

    class FakeFrame:
        empty = False
        def iterrows(self):
            start = date(2024, 1, 1)
            for index in range(100):
                yield start + timedelta(days=index), {"Close": 4.5}
            yield start + timedelta(days=100), {"Close": -0.1}

    class FakeTicker:
        def history(self, **kwargs):
            return FakeFrame()

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=lambda symbol: FakeTicker()))
    result = fetch_risk_free(date(2024, 1, 1), date(2024, 6, 1))
    assert len(result) == 101
    assert any(value < 0 for value in result.values())


def test_direction_metrics_compares_against_both_constant_direction_baselines():
    result = direction_metrics([0.02, -0.01, 0.03, -0.02], [0.01, 0.01, -0.01, -0.01])
    assert result["direction_accuracy"] == pytest.approx(0.5)
    assert result["balanced_direction_accuracy"] == pytest.approx(0.5)
    assert result["directional_coverage"] == pytest.approx(1.0)
    assert result["baseline_always_positive_accuracy"] == pytest.approx(0.5)
    assert result["baseline_always_negative_accuracy"] == pytest.approx(0.5)


def test_direction_metrics_treats_zero_forecasts_as_abstentions_not_down_predictions():
    result = direction_metrics([0.02, -0.01, 0.03, -0.02], [0.0, 0.0, 0.0, 0.0])
    assert result["direction_accuracy"] is None
    assert result["balanced_direction_accuracy"] is None
    assert result["directional_coverage"] == 0.0
    assert result["baseline_always_positive_accuracy"] == pytest.approx(0.5)
    assert result["baseline_always_negative_accuracy"] == pytest.approx(0.5)


def test_direction_metrics_exposes_imbalance_against_always_positive_baseline():
    result = direction_metrics([0.02, 0.01, 0.03, -0.02], [0.01, 0.01, 0.01, 0.01])
    assert result["direction_accuracy"] == pytest.approx(0.75)
    assert result["balanced_direction_accuracy"] == pytest.approx(0.5)
    assert result["baseline_always_positive_accuracy"] == pytest.approx(0.75)
    assert result["baseline_always_negative_accuracy"] == pytest.approx(0.25)


def test_direction_metrics_counts_neutral_forecasts_as_missed_directional_coverage():
    result = direction_metrics([0.02, -0.01, -0.03, 0.02], [0.01, 0.0, -0.01, -0.01])
    assert result["direction_accuracy"] == pytest.approx(2 / 3)
    assert result["balanced_direction_accuracy"] == pytest.approx(0.75)
    assert result["directional_coverage"] == pytest.approx(0.75)


def test_direction_metrics_rejects_misaligned_or_empty_inputs():
    with pytest.raises(ValueError, match="same non-zero length"):
        direction_metrics([0.01], [])
    with pytest.raises(ValueError, match="same non-zero length"):
        direction_metrics([0.01, 0.02], [0.01])
