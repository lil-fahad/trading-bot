"""Optional Mean-CVaR portfolio optimization through NVIDIA's cuOpt blueprint.

This is a research/reporting integration only. It never emits orders or mutates
the local paper ledger. Heavy GPU and blueprint imports are lazy by design.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

from sim_portfolio.prices import PriceBar


class NvidiaPortfolioUnavailable(RuntimeError):
    """The optional NVIDIA GPU research environment is unavailable."""


class PortfolioDataError(ValueError):
    """The caller-supplied price panel is invalid for portfolio optimization."""


@dataclass(frozen=True)
class NvidiaPortfolioConfig:
    """Long-only, fully-invested Mean-CVaR constraints."""

    risk_aversion: float = 1.0
    confidence: float = 0.95
    min_weight: float = 0.0
    max_weight: float = 1.0
    min_sessions: int = 60
    scenarios: int = 10_000

    def __post_init__(self) -> None:
        values = (self.risk_aversion, self.confidence, self.min_weight, self.max_weight)
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("Portfolio parameters must be finite.")
        if self.risk_aversion <= 0:
            raise ValueError("risk_aversion must be positive.")
        if not 0.5 < self.confidence < 1:
            raise ValueError("confidence must be greater than 0.5 and less than 1.")
        if not 0 <= self.min_weight < self.max_weight <= 1:
            raise ValueError("Weights must satisfy 0 <= min_weight < max_weight <= 1.")
        if isinstance(self.min_sessions, bool) or not isinstance(self.min_sessions, int) or self.min_sessions < 60:
            raise ValueError("min_sessions must be an integer of at least 60.")
        if isinstance(self.scenarios, bool) or not isinstance(self.scenarios, int) or self.scenarios < 100:
            raise ValueError("scenarios must be an integer of at least 100.")


@dataclass(frozen=True)
class NvidiaPortfolioReport:
    solver: str
    method: str
    start_date: str
    end_date: str
    sessions: int
    tickers: tuple[str, ...]
    allocation: tuple[tuple[str, float], ...]
    cash_weight: float
    risk_aversion: float
    confidence: float
    input_sha256: str
    optimizer_result: Mapping[str, object]
    backtest: tuple[Mapping[str, object], ...]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def build_price_matrix(
    bars: Sequence[PriceBar],
    *,
    tickers: Sequence[str] | None = None,
    min_sessions: int = 60,
):
    """Convert validated local long-form PriceBars into a complete wide panel.

    No network access occurs. Incomplete symbol/date coverage is rejected rather
    than silently dropping dates or symbols and biasing the optimization.
    """
    if isinstance(min_sessions, bool) or not isinstance(min_sessions, int) or min_sessions < 60:
        raise PortfolioDataError("At least 60 sessions are required.")
    if not bars:
        raise PortfolioDataError("No price bars were supplied.")

    requested = None
    if tickers is not None:
        requested = {str(ticker).strip().upper() for ticker in tickers}
        if not requested or any(not ticker for ticker in requested):
            raise PortfolioDataError("Requested tickers must be non-empty symbols.")

    grouped: dict[str, dict[date, float]] = {}
    for bar in bars:
        if not isinstance(bar, PriceBar):
            raise PortfolioDataError("All rows must be validated PriceBar instances.")
        if requested is not None and bar.symbol not in requested:
            continue
        symbol_rows = grouped.setdefault(bar.symbol, {})
        if bar.date in symbol_rows:
            raise PortfolioDataError(f"Duplicate price row for {bar.symbol} on {bar.date}.")
        price = float(bar.close)
        if not math.isfinite(price) or price <= 0:
            raise PortfolioDataError("All close prices must be positive and finite.")
        symbol_rows[bar.date] = price

    missing_symbols = sorted(requested - set(grouped)) if requested is not None else []
    if missing_symbols:
        raise PortfolioDataError(f"Requested tickers are missing: {', '.join(missing_symbols)}.")
    if not grouped:
        raise PortfolioDataError("No requested ticker prices remain.")

    symbols = tuple(sorted(grouped))
    all_dates = sorted({day for rows in grouped.values() for day in rows})
    if len(all_dates) < min_sessions:
        raise PortfolioDataError(
            f"Need at least {min_sessions} sessions after filtering; found {len(all_dates)}."
        )
    expected = set(all_dates)
    for symbol, rows in grouped.items():
        if set(rows) != expected:
            missing = len(expected - set(rows))
            extra = len(set(rows) - expected)
            raise PortfolioDataError(
                f"{symbol} has incomplete session coverage (missing={missing}, extra={extra})."
            )

    try:
        import pandas as pd
    except ImportError as exc:
        raise NvidiaPortfolioUnavailable(
            "Install pandas in the optional NVIDIA portfolio research environment."
        ) from exc

    frame = pd.DataFrame(
        {symbol: [grouped[symbol][day] for day in all_dates] for symbol in symbols},
        index=pd.to_datetime(all_dates),
    )
    frame.index.name = "date"
    if frame.isna().any().any() or not frame.index.is_monotonic_increasing:
        raise PortfolioDataError("Price panel contains missing values or unordered dates.")
    return frame


def _require_gpu_solver():
    """Require the actual NVIDIA cuOpt CVXPY solver; never use CPU fallbacks."""
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise NvidiaPortfolioUnavailable(
            "CVXPY/cuOpt is not installed. Set up the NVIDIA portfolio-optimization "
            "blueprint in a CUDA-compatible Linux or WSL2 research environment."
        ) from exc

    if not hasattr(cp, "CUOPT"):
        raise NvidiaPortfolioUnavailable(
            "This CVXPY build does not expose cp.CUOPT; refusing CPU solver fallback."
        )
    installed = {str(solver) for solver in cp.installed_solvers()}
    if str(cp.CUOPT) not in installed:
        raise NvidiaPortfolioUnavailable(
            f"NVIDIA cuOpt is not installed in CVXPY (available solvers: {sorted(installed)})."
        )
    try:
        import cuml  # noqa: F401 - required by the blueprint's GPU KDE scenarios
    except ImportError as exc:
        raise NvidiaPortfolioUnavailable(
            "RAPIDS cuML is required for GPU KDE scenario generation."
        ) from exc
    return cp, {"solver": cp.CUOPT, "verbose": False, "solver_method": "PDLP"}


def _load_blueprint():
    """Load NVIDIA's maintained portfolio-optimization blueprint lazily."""
    try:
        import numpy as np
        import pandas as pd
        from portfolio_optimization import backtest, cvar_optimizer, cvar_utils, utils
        from portfolio_optimization.cvar_parameters import CvarParameters
        from portfolio_optimization.portfolio import Portfolio
        from portfolio_optimization.settings import (
            KDESettings,
            ReturnsComputeSettings,
            ScenarioGenerationSettings,
        )
    except ImportError as exc:
        raise NvidiaPortfolioUnavailable(
            "NVIDIA's portfolio_optimization blueprint is not on PYTHONPATH. "
            "Clone https://github.com/NVIDIA-AI-Blueprints/portfolio-optimization "
            "and configure its documented CUDA extra; do not install an unrelated "
            "PyPI package named portfolio_optimization."
        ) from exc
    return {
        "np": np,
        "pd": pd,
        "backtest": backtest,
        "cvar_optimizer": cvar_optimizer,
        "cvar_utils": cvar_utils,
        "utils": utils,
        "CvarParameters": CvarParameters,
        "Portfolio": Portfolio,
        "KDESettings": KDESettings,
        "ReturnsComputeSettings": ReturnsComputeSettings,
        "ScenarioGenerationSettings": ScenarioGenerationSettings,
    }


def _json_value(value):
    """Convert blueprint/Pandas/NumPy scalar values to JSON-safe values."""
    if hasattr(value, "to_dict"):
        try:
            return _json_value(value.to_dict())
        except TypeError:
            pass
    if hasattr(value, "item"):
        try:
            return _json_value(value.item())
        except (ValueError, TypeError):
            pass
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (date,)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _input_hash(bars: Iterable[PriceBar], symbols: set[str]) -> str:
    rows = [
        {
            "date": bar.date.isoformat(),
            "symbol": bar.symbol,
            "close": str(bar.close),
            "dividend": str(bar.dividend),
            "split_ratio": str(bar.split_ratio),
        }
        for bar in bars
        if bar.symbol in symbols
    ]
    rows.sort(key=lambda row: (row["date"], row["symbol"]))
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def optimize_mean_cvar(
    bars: Sequence[PriceBar],
    *,
    tickers: Sequence[str] | None = None,
    config: NvidiaPortfolioConfig | None = None,
) -> NvidiaPortfolioReport:
    """Optimize long-only weights with NVIDIA cuOpt and benchmark equal weight.

    Caller supplies all local price bars. This function does not fetch prices,
    update the paper ledger, create signals, or place orders.
    """
    settings = config or NvidiaPortfolioConfig()
    symbols = None if tickers is None else tuple(str(item).strip().upper() for item in tickers)
    prices = build_price_matrix(bars, tickers=symbols, min_sessions=settings.min_sessions)
    _, solver_settings = _require_gpu_solver()
    api = _load_blueprint()

    returns_dict = api["utils"].calculate_returns(
        prices,
        regime_dict=None,
        returns_compute_settings=api["ReturnsComputeSettings"](return_type="LOG"),
    )
    scenario_settings = api["ScenarioGenerationSettings"](
        num_scen=settings.scenarios,
        fit_type="kde",
        kde_settings=api["KDESettings"](device="GPU"),
    )
    returns_dict = api["cvar_utils"].generate_cvar_data(returns_dict, scenario_settings)

    params = api["CvarParameters"](
        w_min=settings.min_weight,
        w_max=settings.max_weight,
        c_min=0.0,
        c_max=0.0,
        risk_aversion=settings.risk_aversion,
        confidence=settings.confidence,
    )
    optimizer = api["cvar_optimizer"].CVaR(returns_dict, params)
    result_row, optimal_portfolio = optimizer.solve_optimization_problem(
        solver_settings=solver_settings,
        print_results=False,
    )

    tickers_out = tuple(str(ticker) for ticker in optimal_portfolio.tickers)
    weights = api["np"].asarray(optimal_portfolio.weights, dtype=float).flatten()
    if len(weights) != len(tickers_out) or not api["np"].isfinite(weights).all():
        raise NvidiaPortfolioUnavailable("cuOpt returned an invalid allocation vector.")
    if (weights < -1e-8).any() or (weights > settings.max_weight + 1e-6).any():
        raise NvidiaPortfolioUnavailable("cuOpt allocation violates configured long-only weight bounds.")
    cash = float(api["np"].asarray(optimal_portfolio.cash).squeeze())
    if not math.isfinite(cash) or abs(cash) > 1e-6:
        raise NvidiaPortfolioUnavailable("cuOpt did not return the required fully-invested allocation.")
    if abs(float(weights.sum()) - 1.0) > 1e-5:
        raise NvidiaPortfolioUnavailable("cuOpt weights do not sum to 1 within tolerance.")

    equal_weight = api["Portfolio"](
        name="Equal Weight",
        tickers=list(returns_dict["tickers"]),
        weights=api["np"].ones(len(returns_dict["tickers"])) / len(returns_dict["tickers"]),
        cash=0.0,
    )
    tester = api["backtest"].portfolio_backtester(
        optimal_portfolio,
        returns_dict,
        risk_free_rate=0.0,
        test_method="historical",
        benchmark_portfolios=[equal_weight],
    )
    backtest_results, _ = tester.backtest_against_benchmarks(plot_returns=False)
    if not hasattr(backtest_results, "to_dict"):
        raise NvidiaPortfolioUnavailable("NVIDIA backtest returned an unsupported result object.")

    return NvidiaPortfolioReport(
        solver="NVIDIA cuOpt GPU",
        method="Mean-CVaR",
        start_date=prices.index[0].date().isoformat(),
        end_date=prices.index[-1].date().isoformat(),
        sessions=len(prices),
        tickers=tickers_out,
        allocation=tuple(sorted(
            ((ticker, float(weight)) for ticker, weight in zip(tickers_out, weights)),
            key=lambda item: item[1],
            reverse=True,
        )),
        cash_weight=cash,
        risk_aversion=settings.risk_aversion,
        confidence=settings.confidence,
        input_sha256=_input_hash(bars, set(tickers_out)),
        optimizer_result=_json_value(result_row),
        backtest=tuple(_json_value(backtest_results.to_dict(orient="records"))),
    )
