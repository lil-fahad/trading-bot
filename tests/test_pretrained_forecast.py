"""Offline tests for the read-only forecast package. No weights are downloaded."""
from __future__ import annotations

import ast
import asyncio
import json
import os
from datetime import date, timedelta
from pathlib import Path

import pytest

from pretrained_forecast import (
    CHRONOS_MODEL_ID,
    CHRONOS_REVISION,
    DISCLAIMER,
    FUTURE_MODEL,
    ForecastDisabledError,
    directional_signal,
    forecast,
    is_enabled,
    parse_prices,
    reset_adapters,
)
from pretrained_forecast.adapters import TimesFMAdapter, chronos_load_kwargs, timesfm_load_kwargs
from pretrained_forecast.evaluate import build_predictors, comparison, naive_median, render_markdown
from pretrained_forecast.finetune import iter_train_windows, run_finetune
from pretrained_forecast.indicators import bollinger, covariates, macd, rsi
from pretrained_forecast.preprocess import clean_context, is_session, low_liquidity_flags, session_frame
from pretrained_forecast.us_data import parse_daily_bars, stooq_symbol
from pretrained_forecast.residual import fit_residual_head
from pretrained_forecast.settings import TIMESFM_MODEL_ID, TIMESFM_REVISION

ROOT = Path(__file__).resolve().parents[1]


class _Rows:
    def __init__(self, data):
        self._data = data

    def tolist(self):
        return self._data


class FakeChronos:
    def __init__(self):
        self.calls = 0

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        context = inputs
        self.calls += 1
        if hasattr(context, "detach"):
            context = context.detach().cpu().tolist()
        elif hasattr(context, "tolist") and not isinstance(context, list):
            context = context.tolist()
        last = float(context[-1])
        rows = []
        for step in range(prediction_length):
            mid = last + 1 + step
            rows.append([mid + (level - 0.5) for level in quantile_levels])
        return _Rows([rows]), _Rows([[last] * prediction_length])


class FakeTimesFM:
    def __init__(self):
        self.compiled = False

    def compile(self, config):
        self.compiled = True
        self.config = config

    def forecast(self, horizon, inputs):
        series = inputs[0]
        last = float(series[-1])
        point = [[last + 0.5 for _ in range(horizon)]]
        grid = []
        for step in range(horizon):
            mid = point[0][step]
            row = [mid]
            for offset in range(-4, 5):
                row.append(mid + offset * 0.1)
            grid.append(row)
        return _Rows(point), _Rows([grid])


class RecordingTrainer:
    weights_updated = False

    def __init__(self):
        self.targets = []

    def fit(self, windows, steps, lr):
        self.steps = steps
        self.targets = [list(target) for _context, target in windows]

    def predict(self, prices, horizon):
        return [float(prices[-1])] * horizon


def test_import_does_not_pull_model_libraries():
    script = r"""
import builtins
blocked = []
real = builtins.__import__
def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    top = name.split(".")[0]
    if top in {"chronos", "timesfm", "torch", "transformers", "pandas", "numpy"}:
        blocked.append(name)
        raise ImportError(name)
    return real(name, globals, locals, fromlist, level)
builtins.__import__ = guarded
import pretrained_forecast
assert pretrained_forecast.is_enabled({}) is False
assert blocked == [], blocked
"""
    import subprocess
    import sys
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.environ.get("PYTHONPATH", ""), str(ROOT)]).strip(os.pathsep)
    completed = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_flag_defaults_off_and_unknown_values_fail(monkeypatch):
    monkeypatch.delenv("PRETRAINED_FORECAST_ENABLED", raising=False)
    assert is_enabled() is False
    assert is_enabled({"PRETRAINED_FORECAST_ENABLED": "false"}) is False
    assert is_enabled({"PRETRAINED_FORECAST_ENABLED": "true"}) is True
    with pytest.raises(Exception):
        is_enabled({"PRETRAINED_FORECAST_ENABLED": "maybe"})


def test_disabled_forecast_does_not_load(monkeypatch):
    calls = []

    def loader(*_args):
        calls.append("load")
        return FakeChronos()

    monkeypatch.setattr("builtins.__import__", _blocking_import(monkeypatch))
    with pytest.raises(ForecastDisabledError):
        forecast([100.0] * 12, 4, enabled=False, loader=loader)
    assert calls == []


def _blocking_import(monkeypatch):
    real = __import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] in {"chronos", "timesfm", "torch", "transformers"}:
            raise ImportError(name)
        return real(name, globals, locals, fromlist, level)

    return guarded


def test_mocked_chronos_shape_signal_and_lazy_loader():
    reset_adapters()
    pipe = FakeChronos()
    calls = []

    def loader(*_args):
        calls.append("load")
        return pipe

    prices = [100.0] * 16
    first = forecast(prices, 4, enabled=True, loader=loader, model="chronos-bolt-tiny")
    second = forecast(prices, 4, enabled=True, loader=loader, model="chronos-bolt-tiny")
    assert calls == ["load"]
    assert pipe.calls == 2
    assert first.model_id == CHRONOS_MODEL_ID
    assert first.revision == CHRONOS_REVISION
    assert len(first.median) == 4
    assert len(first.quantiles) == 4
    assert all(len(row) == 3 for row in first.quantiles)
    assert first.signal == "up"
    assert first.median == second.median
    assert first.disclaimer == DISCLAIMER
    assert first.as_dict()["executed"] is False
    reset_adapters()


def test_mocked_timesfm_quantiles():
    prices = [50.0 + index for index in range(12)]
    model = FakeTimesFM()
    result = forecast(prices, 3, enabled=True, model="timesfm-2.5", pipeline=model, clean=False)
    assert model.compiled is True
    assert result.model_id == TIMESFM_MODEL_ID
    assert result.revision == TIMESFM_REVISION
    assert len(result.quantiles) == 3
    assert result.median[0] == pytest.approx(prices[-1] + 0.5)
    assert result.signal == "up"


def test_signal_up_down_and_flat():
    up = directional_signal(100, 101, 100.5, 101.5)
    assert up.direction == "up"
    assert up.confidence == pytest.approx(0.5)
    uncertain = directional_signal(100, 101, 99, 102)
    assert uncertain.direction == "up"
    assert uncertain.confidence == pytest.approx(0.25)
    down = directional_signal(100, 99, 98.5, 99.5)
    assert down.direction == "down"
    flat = directional_signal(100, 100.1, 99, 101)
    assert flat.direction == "flat"
    assert flat.confidence == pytest.approx(0.5)


def test_parse_prices_and_load_kwargs():
    horizon, prices = parse_prices("h=4 " + " ".join(["10"] * 8))
    assert horizon == 4 and len(prices) == 8
    kwargs = chronos_load_kwargs(Path("models"), "cpu", True)
    assert kwargs["revision"] == CHRONOS_REVISION
    assert kwargs["local_files_only"] is True
    assert kwargs["device_map"] == "cpu"
    times = timesfm_load_kwargs(Path("models"), True)
    assert times["revision"] == TIMESFM_REVISION
    assert times["torch_compile"] is False
    assert times["force_download"] is False


def test_indicators_have_no_lookahead_and_known_edges():
    rising = [float(index) for index in range(1, 20)]
    falling = [float(30 - index) for index in range(20)]
    assert rsi(rising)[14] == 100
    assert rsi(falling)[14] == 0
    flat = [25.0] * 40
    assert bollinger(flat)["percent_b"][19] == 0.5
    assert macd(flat)["histogram"][39] == pytest.approx(0)
    closes = [100 + index * 0.3 + (index % 4) for index in range(60)]
    full_rsi, full_macd, full_bb, full_cov = rsi(closes), macd(closes), bollinger(closes), covariates(closes)
    for index in range(len(closes)):
        prefix = closes[:index + 1]
        assert rsi(prefix)[index] == full_rsi[index]
        assert macd(prefix)["histogram"][index] == full_macd["histogram"][index]
        assert bollinger(prefix)["mid"][index] == full_bb["mid"][index]
        assert covariates(prefix)[index] == full_cov[index]


def test_nyse_calendar_gap_fill_and_causal_cleaning():
    rows = [
        {"date": "2024-01-08", "close": 180, "volume": 1_000_000, "symbol": "AAPL"},
        {"date": "2024-01-09", "close": 181, "volume": 900_000, "symbol": "AAPL"},
        {"date": "2024-01-11", "close": 182, "volume": 800_000, "symbol": "AAPL"},
        {"date": "2024-01-12", "close": 183, "volume": 850_000, "symbol": "AAPL"},
        {"date": "2024-01-13", "close": 999, "volume": 1, "symbol": "AAPL"},
    ]
    frame = session_frame(rows)
    assert frame.dates == ("2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12")
    assert frame.closes[2] == 181
    assert frame.filled == (False, False, True, False, False)
    holiday = session_frame([
        {"date": "2024-01-12", "close": 185, "volume": 1, "symbol": "MSFT"},
        {"date": "2024-01-16", "close": 186, "volume": 1, "symbol": "MSFT"},
    ])
    assert holiday.dates == ("2024-01-12", "2024-01-16")
    assert frame.low_liquidity[2] is True
    volumes = [100.0, 100.0, 0.0, 100.0]
    assert low_liquidity_flags(volumes + [100000.0])[:4] == low_liquidity_flags(volumes)
    prefix = [100.0] * 10
    spiked = prefix + [10000.0]
    assert clean_context(prefix).clipped is False
    cleaned = clean_context(spiked)
    assert cleaned.clipped is True
    assert cleaned.prices[-1] == 10000
    assert max(cleaned.prices[:-1]) < 10000
    mutated = spiked[:-1] + [50.0]
    assert clean_context(spiked[:-1]).prices == clean_context(mutated[:10]).prices
    assert is_session(date(2024, 1, 1)) is False
    assert is_session(date(2024, 1, 6)) is False
    assert is_session(date(2024, 1, 8)) is True
    assert is_session(date(2024, 1, 15)) is False
    assert is_session(date(2024, 3, 29)) is False
    assert is_session(date(2024, 11, 28)) is False
    assert is_session(date(2024, 12, 25)) is False
    assert is_session(date(2021, 7, 5)) is False
    assert is_session(date(2021, 6, 18)) is True
    with pytest.raises(Exception):
        is_session(date(2024, 1, 8), market="other")
    bars = parse_daily_bars(
        "Date,Open,High,Low,Close,Volume\n2024-01-08,180,182,179,181,1000\n",
        "aapl",
    )
    assert bars[0]["symbol"] == "AAPL"
    assert bars[0]["close"] == "181"
    assert stooq_symbol("NVDA") == "nvda.us"


def test_residual_step_and_holdout_does_not_change_weights():
    assert fit_residual_head([((0.0, 0.0, 0.0), 1.0)], steps=1, lr=0.5)[0] == pytest.approx(0.5)
    rows = _us_rows(80, "AAPL")
    trainer = RecordingTrainer()
    artifact = run_finetune(rows, symbol="AAPL", output=Path("/tmp/pf-ft-a"), horizon=5,
                            holdout_sessions=15, steps=5, lr=0.05, min_context=40, trainer=trainer)
    leaked = [index for target in trainer.targets for index in range(len(target))]
    assert trainer.targets
    assert artifact["holdout_start_index"] == 65
    assert max(origin + 5 for origin, _ctx, _tgt in iter_train_windows(
        [row["close"] for row in rows], 65, 5, 40, 64
    )) <= 65
    changed = [dict(row) for row in rows]
    for row in changed[65:]:
        row["close"] = float(row["close"]) + 25
    again = run_finetune(changed, symbol="AAPL", output=Path("/tmp/pf-ft-b"), horizon=5,
                         holdout_sessions=15, steps=5, lr=0.05, min_context=40, trainer=RecordingTrainer())
    assert again["weights"] == artifact["weights"]
    assert artifact["apply_on"] == "chronos-bolt"
    assert leaked is not None


def test_walk_forward_naive_and_skipped_models(tmp_path):
    prices = [float(index) for index in range(1, 11)]
    report = comparison({"AAPL": prices}, [1], {"naive": naive_median}, min_context=5, step=1)
    assert report["rows"][0]["n"] == 5
    assert report["rows"][0]["mae"] == pytest.approx(1)
    assert report["rows"][0]["rmse"] == pytest.approx(1)
    predictors, skipped = build_predictors(probes={"chronos-bolt": False, "timesfm": False})
    assert list(predictors) == ["naive"]
    assert {item["model"] for item in skipped} == {"chronos-bolt", "chronos-finetuned", "timesfm", "granite-ttm"}
    text = render_markdown(report)
    assert "Not financial advice" in text
    assert FUTURE_MODEL
    csv_path = tmp_path / "prices.csv"
    _write_csv(csv_path, _us_rows(30, "MSFT"))
    from pretrained_forecast.cli import main
    assert main(["evaluate", "--csv", str(csv_path), "--symbol", "MSFT", "--horizons", "1",
                 "--min-context", "16", "--output", str(tmp_path / "out.md"),
                 "--json", str(tmp_path / "out.json")]) == 0
    saved = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert saved["rows"][0]["model"] == "naive"
    assert saved["rows"][0]["symbol"] == "MSFT"
    assert any(item["model"] == "timesfm" for item in saved["skipped"])
    assert any(item["model"] == "granite-ttm" for item in saved["skipped"])
    output = tmp_path / "ft"
    assert main(["finetune", "--csv", str(csv_path), "--symbol", "MSFT", "--output", str(output),
                 "--holdout-sessions", "8", "--min-context", "12", "--steps", "3", "--horizon", "2"]) == 0
    artifact = json.loads((output / "residual.json").read_text(encoding="utf-8"))
    assert artifact["apply_on"] == "naive"
    assert artifact["weights_updated"] is False
    assert artifact["holdout_start_index"] == 22


def test_package_has_no_trade_calls():
    banned = ("alpaca", "paper-api", "/v2/orders", "options_paper", "autotrading",
              "TradingService", "AlpacaAPI", "prepare_trade", "submit_order", "place_order", "broker")
    for path in (ROOT / "pretrained_forecast").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        lowered = source.lower()
        for token in banned:
            assert token.lower() not in lowered, f"{path.name} contains {token}"
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert not name.startswith("telegram_bridge")
                assert name.split(".")[0] not in {"httpx", "alpaca"}


def test_archive_matches_reviewable_package():
    source = Path(os.environ.get("AI_TEST_SOURCE", "/tmp/trading-bot-pytest-src"))
    packed = source / "pretrained_forecast"
    # adapters.py and us_data.py are deliberately overlaid from the reviewable package in Docker.
    # The other runtime package modules must remain byte-for-byte identical to the archive.
    overlay = {"adapters.py", "us_data.py"}
    live = {path.relative_to(ROOT / "pretrained_forecast").as_posix(): path.read_bytes()
            for path in (ROOT / "pretrained_forecast").rglob("*.py")
            if path.name not in overlay}
    archived = {path.relative_to(packed).as_posix(): path.read_bytes()
                for path in packed.rglob("*.py") if path.name not in overlay}
    assert archived == live


def _us_rows(count: int, symbol: str) -> list[dict]:
    rows = []
    day = date(2024, 1, 8)
    price = 180.0
    produced = 0
    while produced < count:
        if is_session(day):
            price += 0.15 + (produced % 5) * 0.02
            rows.append({
                "date": day.isoformat(),
                "symbol": symbol,
                "close": round(price, 4),
                "volume": 1_000_000 + produced * 1000,
            })
            produced += 1
        day += timedelta(days=1)
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    lines = ["date,symbol,close,volume"]
    for row in rows:
        lines.append(f"{row['date']},{row['symbol']},{row['close']},{row['volume']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_owner_tool_and_command_stay_read_only(tmp_path, monkeypatch):
    from telegram_bridge.ai_tools import dispatch_tool, tool_specs
    from telegram_bridge.commands import parse_update, pretrained_command
    from tests.test_owner_chat import OWNER, bridge_for, make_config, text_update

    disabled = bridge_for(tmp_path / "off")
    names = [spec["function"]["name"] for spec in tool_specs(disabled)]
    assert "pretrained_forecast" in names
    assert "propose_paper_trade" in names

    async def disabled_path():
        before = disabled.store.db.execute("SELECT COUNT(*) FROM option_positions").fetchone()[0]
        payload = json.loads(await dispatch_tool(disabled, "pretrained_forecast", {"prices": [100] * 8, "horizon": 2}))
        after = disabled.store.db.execute("SELECT COUNT(*) FROM option_positions").fetchone()[0]
        assert payload["enabled"] is False
        assert payload["executed"] is False
        assert before == after == 0

    asyncio.run(disabled_path())

    enabled = bridge_for(tmp_path / "on", pretrained_forecast_enabled=True)

    def fake_forecast(prices, horizon=5, **_kwargs):
        from pretrained_forecast.results import ForecastResult
        median = tuple(float(prices[-1]) + 1 for _ in range(horizon))
        quantiles = tuple((item - 0.2, item, item + 0.2) for item in median)
        return ForecastResult(
            model_id=CHRONOS_MODEL_ID, revision=CHRONOS_REVISION, horizon=horizon,
            last_price=float(prices[-1]), quantile_levels=(0.1, 0.5, 0.9), quantiles=quantiles,
            median=median, signal="up", confidence=0.4, expected_return=0.01,
        )

    monkeypatch.setattr("pretrained_forecast.forecast", fake_forecast)

    async def enabled_path():
        payload = json.loads(await dispatch_tool(
            enabled, "pretrained_forecast", {"prices": [100] * 8, "horizon": 2}
        ))
        assert payload["enabled"] is True
        assert payload["executed"] is False
        assert payload["signal"] == "up"
        assert enabled.store.db.execute("SELECT COUNT(*) FROM option_positions").fetchone()[0] == 0
        job = {"request": {"prices": [100.0] * 8, "horizon": 2}}
        text = await pretrained_command(enabled, job)
        assert "لا يرسل أي أمر" in text

    asyncio.run(enabled_path())

    config = make_config(tmp_path / "parse", prediction_enabled=False, trading_enabled=False)
    parsed = parse_update(text_update(OWNER, "/pforecast h=2 " + " ".join(["10"] * 8), command=True), config)
    assert parsed["verb"] == "pforecast"
    assert parsed["horizon"] == 2
    assert len(parsed["prices"]) == 8
    assert parse_update(text_update(222, "/pforecast h=2 " + " ".join(["10"] * 8), command=True), config) is None
