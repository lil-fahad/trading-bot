"""Offline tests for the optional IBM Granite TTM benchmark adapter."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from pretrained_forecast.granite_ttm import GraniteTTMPredictor


class FakeFrame:
    columns = ["close"]

    def __init__(self, values):
        self.values = values
        self.iloc = self

    def __len__(self):
        return 1

    def __getitem__(self, _index):
        return self

    def __getitem__(self, key):
        if key == "close":
            return self.values
        raise KeyError(key)


class FakeSeries:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakePipeline:
    def __call__(self, frame):
        assert len(frame) <= 512
        return FakeOutput()


class FakeOutput:
    columns = ["close"]
    iloc = None

    def __init__(self):
        self.iloc = self

    def __len__(self):
        return 1

    def __getitem__(self, _index):
        return self

    def __getitem__(self, key):
        if key == "close":
            return FakeSeries([101.0, 102.0, 103.0])
        raise KeyError(key)


def test_granite_ttm_loads_lazily_and_returns_requested_point_forecast(monkeypatch):
    calls = []

    def loader(cache_dir: Path, local_only: bool):
        calls.append((cache_dir, local_only))
        return FakePipeline()

    monkeypatch.setitem(sys.modules, "pandas", SimpleNamespace(DataFrame=lambda data: data, bdate_range=lambda **kwargs: list(range(kwargs["periods"]))))
    predictor = GraniteTTMPredictor("cache", loader=loader)
    assert calls == []
    assert predictor([100.0] * 12, 2) == [101.0, 102.0]
    assert calls == [(Path("cache"), True)]


def test_granite_ttm_rejects_invalid_context_and_horizon(monkeypatch):
    sys.modules["pandas"] = SimpleNamespace(DataFrame=lambda data: data, bdate_range=lambda **kwargs: list(range(kwargs["periods"])))
    predictor = GraniteTTMPredictor(pipeline=FakePipeline())
    with pytest.raises(ValueError, match="at least 8"):
        predictor([100.0] * 7, 2)
    with pytest.raises(ValueError, match="between 1 and 96"):
        predictor([100.0] * 8, 97)
