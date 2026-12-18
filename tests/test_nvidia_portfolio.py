"""CPU-only contract tests for the optional NVIDIA portfolio adapter."""
from __future__ import annotations

import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nvidia_portfolio.optimizer import (  # noqa: E402
    NvidiaPortfolioConfig,
    NvidiaPortfolioUnavailable,
    PortfolioDataError,
    _require_gpu_solver,
    build_price_matrix,
)
from sim_portfolio.market import nyse_sessions  # noqa: E402
from sim_portfolio.prices import PriceBar  # noqa: E402


def make_bars(symbols=("AAPL", "MSFT"), count=65):
    sessions = nyse_sessions(date(2024, 1, 2), date(2024, 5, 1))
    sessions = sessions[:count]
    return [
        PriceBar(day, Decimal(str(100 + index + symbol_index)), symbol)
        for symbol_index, symbol in enumerate(symbols)
        for index, day in enumerate(sessions)
    ]


def test_config_rejects_invalid_risk_and_weight_bounds():
    with pytest.raises(ValueError, match="risk_aversion"):
        NvidiaPortfolioConfig(risk_aversion=0)
    with pytest.raises(ValueError, match="confidence"):
        NvidiaPortfolioConfig(confidence=1.0)
    with pytest.raises(ValueError, match="Weights"):
        NvidiaPortfolioConfig(min_weight=0.5, max_weight=0.5)


def test_price_matrix_builds_sorted_complete_panel_and_filters_tickers():
    bars = make_bars()
    frame = build_price_matrix(bars, tickers=["MSFT", "AAPL"])
    assert list(frame.columns) == ["AAPL", "MSFT"]
    assert len(frame) == 65
    assert frame.index.is_monotonic_increasing
    assert not frame.isna().any().any()
    filtered = build_price_matrix(bars, tickers=["AAPL"])
    assert list(filtered.columns) == ["AAPL"]


def test_price_matrix_rejects_short_or_incomplete_history():
    with pytest.raises(PortfolioDataError, match="at least 60"):
        build_price_matrix(make_bars(count=20))
    bars = make_bars()
    with pytest.raises(PortfolioDataError, match="incomplete session coverage"):
        build_price_matrix(bars[:-1])


def test_price_matrix_rejects_missing_requested_ticker():
    with pytest.raises(PortfolioDataError, match="missing"):
        build_price_matrix(make_bars(), tickers=["NVDA"])


def test_cuopt_runtime_fails_closed_without_nvidia_solver(monkeypatch):
    fake_cvxpy = SimpleNamespace(CUOPT="CUOPT", installed_solvers=lambda: ["CLARABEL", "SCS"])
    monkeypatch.setitem(sys.modules, "cvxpy", fake_cvxpy)
    with pytest.raises(NvidiaPortfolioUnavailable, match="Do not|cuOpt is not installed|not installed"):
        _require_gpu_solver()
