"""Regression tests for safe walk-forward evaluation inputs."""

import math

import pytest

from pretrained_forecast.errors import ForecastError
from pretrained_forecast.evaluate import walk_forward


@pytest.mark.parametrize(
    ("horizon", "min_context", "step"),
    [
        (0, 2, 1),
        (-1, 2, 1),
        (1, 0, 1),
        (1, -1, 1),
        (1, 5, 0),
        (1, 5, -1),
    ],
)
def test_walk_forward_rejects_non_positive_window_parameters(horizon, min_context, step):
    with pytest.raises(ForecastError):
        walk_forward([10.0, 11.0, 12.0, 13.0], horizon, lambda prices, h: [prices[-1]] * h,
                     min_context, step)


@pytest.mark.parametrize("bad_forecast", [math.nan, math.inf, -math.inf])
def test_walk_forward_rejects_non_finite_predictions(bad_forecast):
    with pytest.raises(ForecastError):
        walk_forward(
            [10.0, 11.0, 12.0, 13.0],
            1,
            lambda prices, horizon: [bad_forecast],
            min_context=2,
            step=1,
        )


def test_walk_forward_keeps_valid_non_overlapping_scoring():
    rows = walk_forward(
        [10.0, 11.0, 12.0, 13.0, 14.0],
        1,
        lambda prices, horizon: [prices[-1]],
        min_context=2,
        step=1,
    )
    assert len(rows) == 3
    assert rows[0]["origin"] == 2
    assert rows[-1]["origin"] == 4
