from __future__ import annotations

from datetime import date, timedelta
import math

import pytest

from research_models.panel import FEATURE_NAMES, build_symbol_samples, feature_vector
from research_models.splits import chronological_split
from research_models.ensemble import inverse_error_weights


def _series(count: int = 500):
    dates = []
    day = date(2018, 1, 1)
    while len(dates) < count:
        if day.weekday() < 5:
            dates.append(day.isoformat())
        day += timedelta(days=1)
    closes = [
        100.0 * math.exp(0.0003 * i + 0.012 * math.sin(i / 9) + 0.004 * math.sin(i / 2.7))
        for i in range(count)
    ]
    volumes = [1_000_000.0 + 100_000.0 * math.sin(i / 5) for i in range(count)]
    return dates, closes, volumes


def test_feature_vector_is_causal_and_has_stable_schema():
    dates, closes, volumes = _series()
    origin = 250
    original = feature_vector(closes[: origin + 1], volumes[: origin + 1])
    changed_future = closes[:]
    changed_future[origin + 1 :] = [value * 3.0 for value in changed_future[origin + 1 :]]
    after = feature_vector(changed_future[: origin + 1], volumes[: origin + 1])
    assert len(original) == len(FEATURE_NAMES)
    assert original == pytest.approx(after)
    assert all(math.isfinite(value) for value in original)


def test_panel_labels_use_forward_horizon_and_include_label_end_date():
    dates, closes, volumes = _series()
    samples = build_symbol_samples("AAPL", dates, closes, volumes, horizon=5, min_context=60)
    sample = samples[0]
    assert sample.as_of == dates[60]
    assert sample.label_end == dates[65]
    assert sample.target_return == pytest.approx(closes[65] / closes[60] - 1.0)
    assert sample.direction == int(sample.target_return > 0)


def test_chronological_split_purges_labels_across_boundaries():
    dates, closes, volumes = _series(900)
    samples = build_symbol_samples("AAPL", dates, closes, volumes, horizon=5, min_context=60)
    split = chronological_split(samples, validation_fraction=0.15, test_fraction=0.15)
    assert split.train and split.validation and split.test
    assert max(item.as_of for item in split.train) < min(item.as_of for item in split.validation)
    assert max(item.label_end for item in split.train) < min(item.as_of for item in split.validation)
    assert max(item.label_end for item in split.validation) < min(item.as_of for item in split.test)
    assert max(item.label_end for item in split.test) <= dates[-1]


def test_inverse_error_weights_are_normalized_and_reward_better_validation_score():
    weights = inverse_error_weights({"strong": 0.10, "weak": 0.40, "mid": 0.20})
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["strong"] > weights["mid"] > weights["weak"] > 0


def test_panel_rejects_unsorted_or_duplicate_dates():
    dates, closes, volumes = _series(100)
    with pytest.raises(ValueError, match="strictly increasing"):
        build_symbol_samples("AAPL", dates[::-1], closes[::-1], volumes[::-1], horizon=5, min_context=60)
    duplicate = dates[:]
    duplicate[20] = duplicate[19]
    with pytest.raises(ValueError, match="strictly increasing"):
        build_symbol_samples("AAPL", duplicate, closes, volumes, horizon=5, min_context=60)


def test_forward_label_includes_dividends():
    dates, closes, volumes = _series(100)
    dividends = [0.0] * len(closes)
    dividends[65] = 1.0
    samples = build_symbol_samples("AAPL", dates, closes, volumes, dividends=dividends, horizon=5, min_context=60)
    sample = samples[0]
    expected = (closes[61] / closes[60]) * (closes[62] / closes[61]) * (closes[63] / closes[62]) * (closes[64] / closes[63]) * ((closes[65] + dividends[65]) / closes[64]) - 1.0
    # The first sample's label ends at index 65; a dividend at 66 must not leak into it.
    assert sample.target_return == pytest.approx(expected)


def test_future_prices_do_not_change_an_earlier_panel_feature_row():
    dates, closes, volumes = _series(300)
    original = build_symbol_samples("AAPL", dates, closes, volumes, horizon=5, min_context=60)
    altered = closes[:]
    altered[200:] = [value * 4.0 for value in altered[200:]]
    changed = build_symbol_samples("AAPL", dates, altered, volumes, horizon=5, min_context=60)
    assert original[100].features == pytest.approx(changed[100].features)


def test_fit_pipeline_uses_validation_weights_and_keeps_test_period_separate():
    from research_models.ensemble import fit_research_ensemble

    dates, closes, volumes = _series(900)
    samples = build_symbol_samples("AAPL", dates, closes, volumes, horizon=5, min_context=60)

    class ConstantClassifier:
        def fit(self, matrix, labels, sample_weight=None):
            self.classes_ = [0, 1]
            self.rate = sum(labels) / len(labels)
        def predict_proba(self, matrix):
            return [[1.0 - self.rate, self.rate] for _ in matrix]

    class MeanRegressor:
        def fit(self, matrix, targets, sample_weight=None):
            self.mean = sum(targets) / len(targets)
        def predict(self, matrix):
            return [self.mean for _ in matrix]

    bundle, report = fit_research_ensemble(
        samples,
        factories={"constant_baseline": (ConstantClassifier, MeanRegressor)},
        horizon_sessions=5,
    )
    assert bundle["horizon_sessions"] == 5
    assert bundle["classifier_weights"] == {"constant_baseline": pytest.approx(1.0)}
    assert report["split"]["train_last_label_end"] < report["split"]["validation_start"]
    assert report["split"]["validation_last_label_end"] < report["split"]["test_start"]
    assert report["test"]["ensemble"]["classification"]["n"] == report["split"]["test_samples"]


def test_inference_blends_trained_classifier_and_regressor_without_execution():
    from research_models.ensemble import predict_from_bundle

    class UpClassifier:
        classes_ = [0, 1]
        def predict_proba(self, matrix):
            return [[0.1, 0.9] for _ in matrix]

    class PositiveRegressor:
        def predict(self, matrix):
            return [0.025 for _ in matrix]

    bundle = {
        "format": "research-model-ensemble-v2",
        "feature_names": list(FEATURE_NAMES),
        "horizon_sessions": 5,
        "market_context_symbol": "SPY",
        "classifier_weights": {"candidate": 1.0},
        "regressor_weights": {"candidate": 1.0},
        "models": {"candidate": {"classifier": UpClassifier(), "regressor": PositiveRegressor()}},
    }
    _, closes, volumes = _series(100)
    with pytest.raises(ValueError, match="market benchmark"):
        predict_from_bundle(bundle, closes, volumes)
    result = predict_from_bundle(bundle, closes, volumes, market_closes=closes)
    assert result["direction"] == "up"
    assert result["probability_up"] == pytest.approx(0.9)
    assert result["expected_return"] == pytest.approx(0.025)
    assert result["horizon_sessions"] == 5
    assert result["executed"] is False


def test_market_context_features_are_causal_and_distinguish_relative_strength():
    dates, market, volumes = _series(300)
    closes = [value * (1.0 + 0.0001 * index) for index, value in enumerate(market)]
    origin = 220
    features = feature_vector(closes[: origin + 1], volumes[: origin + 1], market[: origin + 1])
    altered_market = market[:]
    altered_market[origin + 1 :] = [value * 5.0 for value in altered_market[origin + 1 :]]
    after = feature_vector(closes[: origin + 1], volumes[: origin + 1], altered_market[: origin + 1])
    assert len(features) == len(FEATURE_NAMES)
    assert features == pytest.approx(after)
    assert "relative_return_20" in FEATURE_NAMES
    assert "market_volatility_20" in FEATURE_NAMES


def test_training_report_exposes_ranking_and_selective_signal_metrics():
    from research_models.ensemble import fit_research_ensemble

    dates, closes, volumes = _series(900)
    samples = build_symbol_samples("AAPL", dates, closes, volumes, horizon=5, min_context=60)

    class ConstantClassifier:
        def fit(self, matrix, labels, sample_weight=None):
            self.classes_ = [0, 1]
            self.rate = sum(labels) / len(labels)
        def predict_proba(self, matrix):
            return [[1.0 - self.rate, self.rate] for _ in matrix]

    class MeanRegressor:
        def fit(self, matrix, targets, sample_weight=None):
            self.mean = sum(targets) / len(targets)
        def predict(self, matrix):
            return [self.mean for _ in matrix]

    _, report = fit_research_ensemble(
        samples,
        factories={"constant_baseline": (ConstantClassifier, MeanRegressor)},
        horizon_sessions=5,
    )
    classification = report["test"]["ensemble"]["classification"]
    assert "roc_auc" in classification
    assert "selective_signals" in report["test"]
    assert "0.60" in report["test"]["selective_signals"]


def test_classifier_blend_score_uses_brier_for_probability_averaging():
    from research_models.ensemble import classifier_blend_score

    # A high AUC must not outweigh a worse probability calibration score.
    assert classifier_blend_score({"roc_auc": 0.99, "brier": 0.24}) == pytest.approx(0.24)
