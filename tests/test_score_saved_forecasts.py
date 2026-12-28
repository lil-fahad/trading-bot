import csv
from datetime import date

import pytest

from scripts.score_saved_forecasts import build_report, load
from sim_portfolio import SimPortfolioError
from sim_portfolio.market import nyse_sessions

DAYS = tuple(nyse_sessions(date(2024, 1, 2), date(2024, 6, 28)))


def write(path, drop=None):
    closes = [100 + index % 7 + index * 0.05 for index in range(len(DAYS))]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["symbol", "model", "origin_date", "target_date", "horizon", "last", "forecast", "actual", "forecast_return", "actual_return"])
        for model in ("naive", "guess"):
            for index in range(len(DAYS) - 5):
                if (model, index) == drop:
                    continue
                target = index + 5
                gain = 0.0 if model == "naive" else closes[target] / closes[index] - 1
                writer.writerow(["AAPL", model, DAYS[index], DAYS[target], 5, closes[index], closes[index], closes[target], gain, 0])
    return path


def test_scores_saved_forecasts_against_the_rebuilt_prices(tmp_path):
    bars, forecasts = load(write(tmp_path / "f.csv"))
    report = build_report(bars, forecasts)
    assert [bar.date for bar in bars] == list(DAYS)
    assert report["models"]["naive"]["result"]["trades"] == 0
    assert report["models"]["guess"]["result"]["trades"] > 0
    costs = report["models"]["always_long"]["return_by_cost"]
    assert costs["no costs"] > costs["6 bps per side"] > costs["12 bps per side"]
    assert "always_long" not in report["qualified"] and "naive" not in report["qualified"]


def test_rejects_a_model_scored_on_fewer_days(tmp_path):
    with pytest.raises(SimPortfolioError, match="every date"):
        build_report(*load(write(tmp_path / "f.csv", drop=("guess", 3))))
