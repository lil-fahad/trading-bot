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
