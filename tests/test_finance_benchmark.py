from pretrained_finance.benchmark import (
    daily_total_returns,
    daily_excess_returns,
    compound_horizon_return,
    date_cluster_bootstrap,
)


def test_daily_total_returns_includes_cash_dividends():
    result = daily_total_returns(
        [100.0, 101.0, 100.0],
        [0.0, 1.0, 0.5],
    )
    import pytest

    assert result == pytest.approx([0.02, 100.5 / 101.0 - 1.0], abs=1e-12)


def test_daily_excess_returns_uses_aligned_risk_free_returns():
    result = daily_excess_returns([0.02, 0.01], [0.005, 0.005])
    assert result == [1.02 / 1.005 - 1.0, 1.01 / 1.005 - 1.0]


def test_daily_excess_returns_rejects_misaligned_inputs():
    import pytest

    with pytest.raises(ValueError, match="align"):
        daily_excess_returns([0.01, 0.02], [0.001])


def test_compound_horizon_return_compounds_daily_total_returns():
    result = compound_horizon_return([0.01, -0.02, 0.03])
    assert abs(result - (1.01 * 0.98 * 1.03 - 1.0)) < 1e-12


def test_daily_total_returns_rejects_invalid_prices_and_dividends():
    import pytest

    with pytest.raises(ValueError):
        daily_total_returns([100.0, 0.0], [0.0, 0.0])
    with pytest.raises(ValueError):
        daily_total_returns([100.0, 101.0], [0.0, -1.0])


def test_date_cluster_bootstrap_is_paired_and_deterministic():
    rows = [
        {"origin_date": "2024-01-02", "actual_excess_return": 0.02, "candidate": 0.01, "zero_excess": 0.0},
        {"origin_date": "2024-01-02", "actual_excess_return": -0.01, "candidate": -0.005, "zero_excess": 0.0},
        {"origin_date": "2024-01-03", "actual_excess_return": 0.03, "candidate": 0.02, "zero_excess": 0.0},
        {"origin_date": "2024-01-03", "actual_excess_return": -0.02, "candidate": -0.01, "zero_excess": 0.0},
    ]

    first = date_cluster_bootstrap(rows, ["candidate", "zero_excess"], n_bootstrap=200, seed=7)
    second = date_cluster_bootstrap(rows, ["candidate", "zero_excess"], n_bootstrap=200, seed=7)

    assert first == second
    assert first["clusters"] == 2
    assert first["comparisons"]["candidate"]["mae_improvement_vs_baseline"]["estimate"] > 0
    interval = first["comparisons"]["candidate"]["mae_improvement_vs_baseline"]["ci_95"]
    assert interval[0] <= interval[1]
