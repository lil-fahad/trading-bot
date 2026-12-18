"""Walk-forward comparison. Missing model libraries are skipped, not downloaded."""
from __future__ import annotations

import importlib
import json
import math
from pathlib import Path

from .errors import ForecastError
from .finetune import corrected_median, load_artifact
from .preprocess import load_price_csv, session_frame
from .settings import DISCLAIMER
from .signals import direction_label


def naive_median(prices: list[float], horizon: int) -> list[float]:
    if not prices:
        raise ForecastError("Naive forecast needs at least one price.")
    return [float(prices[-1])] * horizon


def walk_forward(prices: list[float], horizon: int, predict, min_context: int, step: int) -> list[dict]:
    """Score fixed-horizon forecasts using only prices available at each origin."""
    if horizon <= 0:
        raise ForecastError("horizon must be positive.")
    if min_context <= 0:
        raise ForecastError("min_context must be positive.")
    if step <= 0:
        raise ForecastError("step must be positive.")

    rows = []
    origin = min_context
    while origin + horizon <= len(prices):
        median = [float(item) for item in predict(list(prices[:origin]), horizon)]
        if len(median) != horizon:
            raise ForecastError("A predictor returned the wrong horizon.")
        if not all(math.isfinite(item) for item in median):
            raise ForecastError("A predictor returned a non-finite price.")
        actual = list(prices[origin:origin + horizon])
        last = float(prices[origin - 1])
        predicted = median[-1]
        realised = float(actual[-1])
        if not math.isfinite(last) or not math.isfinite(realised):
            raise ForecastError("Evaluation prices must be finite.")
        error = predicted - realised
        ape = abs(error) / abs(realised) if realised else None
        rows.append({
            "origin": origin,
            "error": error,
            "ape": ape,
            "direction_hit": direction_label(last, predicted) == direction_label(last, realised),
        })
        origin += step
    return rows


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "mae": None, "rmse": None, "mape": None, "direction_accuracy": None}
    errors = [row["error"] for row in rows]
    apes = [row["ape"] for row in rows if row["ape"] is not None]
    return {
        "n": len(rows),
        "mae": sum(abs(item) for item in errors) / len(errors),
        "rmse": math.sqrt(sum(item * item for item in errors) / len(errors)),
        "mape": (sum(apes) / len(apes)) if apes else None,
        "direction_accuracy": sum(1 for row in rows if row["direction_hit"]) / len(rows),
    }


def comparison(series: dict[str, list[float]], horizons: list[int], predictors: dict, min_context: int, step: int | None = None) -> dict:
    rows = []
    skipped = []
    for symbol, prices in series.items():
        for horizon in horizons:
            stride = horizon if step is None else step
            for name, predict in predictors.items():
                try:
                    scored = walk_forward(prices, horizon, predict, min_context, stride)
                except Exception as exc:
                    skipped.append({
                        "model": name,
                        "symbol": symbol,
                        "horizon": horizon,
                        "reason": f"{exc.__class__.__name__}: {exc}"[:200],
                    })
                    continue
                if not scored:
                    skipped.append({
                        "model": name,
                        "symbol": symbol,
                        "horizon": horizon,
                        "reason": "not enough history",
                    })
                    continue
                metrics = summarize(scored)
                rows.append({"model": name, "symbol": symbol, "horizon": horizon, **metrics})
    return {"disclaimer": DISCLAIMER, "rows": rows, "skipped": skipped}


def render_markdown(report: dict) -> str:
    lines = [
        "# Pretrained forecast comparison",
        "",
        report["disclaimer"],
        "",
        "| model | symbol | horizon | n | MAE | RMSE | MAPE | direction |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["rows"]:
        lines.append(
            "| {model} | {symbol} | {horizon} | {n} | {mae} | {rmse} | {mape} | {direction} |".format(
                model=row["model"],
                symbol=row["symbol"],
                horizon=row["horizon"],
                n=row["n"],
                mae=_fmt(row["mae"]),
                rmse=_fmt(row["rmse"]),
                mape=_fmt(row["mape"]),
                direction=_fmt(row["direction_accuracy"]),
            )
        )
    lines.extend(["", "## Skipped"])
    if report["skipped"]:
        for item in report["skipped"]:
            lines.append(f"- {item['model']}: {item['reason']}")
    else:
        lines.append("None.")
    lines.append("")
    return "\n".join(lines)


def write_report(report: dict, markdown_path: Path | None, json_path: Path | None) -> str:
    text = render_markdown(report)
    if markdown_path is not None:
        Path(markdown_path).write_text(text, encoding="utf-8")
    if json_path is not None:
        Path(json_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return text


def load_series_csv(path: Path, symbol: str | None, market: str, holidays: set[str] | None = None) -> dict[str, list[float]]:
    rows = load_price_csv(path, symbol)
    if symbol:
        frame = session_frame(rows, market=market, holidays=holidays)
        return {symbol.upper(): list(frame.closes)}
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        key = row.get("symbol") or "series"
        grouped.setdefault(key, []).append(row)
    return {key: list(session_frame(items, market=market, holidays=holidays).closes) for key, items in grouped.items()}


def dependency_installed(module: str) -> bool:
    try:
        importlib.import_module(module)
    except ImportError:
        return False
    return True


def build_predictors(
    *,
    probes: dict[str, bool] | None = None,
    finetuned: Path | None = None,
    cache_dir: Path | None = None,
    allow_download: bool = False,
    base_predict=None,
) -> tuple[dict, list[dict]]:
    """Assemble naive plus whichever pretrained models can run offline."""
    probes = probes if probes is not None else {
        "chronos-bolt": dependency_installed("chronos"),
        "timesfm": dependency_installed("timesfm"),
        "granite-ttm": dependency_installed("tsfm_public"),
    }
    predictors = {"naive": naive_median}
    skipped = []
    chronos_predict = None
    if probes.get("chronos-bolt"):
        chronos_predict = base_predict or _live_predict("chronos-bolt-tiny", cache_dir, allow_download)
        if chronos_predict is None:
            skipped.append({"model": "chronos-bolt", "reason": "weights are not available for offline use"})
        else:
            predictors["chronos-bolt"] = chronos_predict
    else:
        skipped.append({"model": "chronos-bolt", "reason": "optional chronos extra is not installed"})
    if finetuned is None:
        skipped.append({"model": "chronos-finetuned", "reason": "no fine-tuned artifact"})
    else:
        artifact = load_artifact(finetuned)
        if artifact.get("apply_on") != "chronos-bolt":
            skipped.append({"model": "chronos-finetuned", "reason": "artifact was fit without Chronos-Bolt"})
        elif chronos_predict is None:
            skipped.append({"model": "chronos-finetuned", "reason": "Chronos-Bolt base is not available"})
        else:
            predictors["chronos-finetuned"] = _residual_predict(chronos_predict, artifact)
    if probes.get("timesfm"):
        times_predict = _live_predict("timesfm-2.5", cache_dir, allow_download)
        if times_predict is None:
            skipped.append({"model": "timesfm", "reason": "weights are not available for offline use"})
        else:
            predictors["timesfm"] = times_predict
    else:
        skipped.append({"model": "timesfm", "reason": "optional timesfm extra is not installed"})
    if probes.get("granite-ttm"):
        granite_predict = _live_predict("granite-ttm", cache_dir, allow_download)
        if granite_predict is None:
            skipped.append({"model": "granite-ttm", "reason": "weights are not available for offline use"})
        else:
            predictors["granite-ttm"] = granite_predict
    else:
        skipped.append({"model": "granite-ttm", "reason": "optional granite-tsfm extra is not installed"})
    return predictors, skipped


def _residual_predict(base_predict, artifact: dict):
    def predict(prices, horizon):
        median = list(base_predict(prices, horizon))
        return corrected_median(prices, median, artifact)
    return predict


def _live_predict(model: str, cache_dir: Path | None, allow_download: bool):
    """Return a median callable when weights are local, or when download is explicit."""
    if model == "granite-ttm":
        repo_id = "ibm-granite/granite-timeseries-ttm-r2"
        if not allow_download and not _weights_present(cache_dir, repo_id):
            return None

        def granite_predict(prices, horizon):
            from .granite_ttm import GraniteTTMPredictor
            predictor = GraniteTTMPredictor(
                cache_dir or "models/pretrained",
                local_files_only=not allow_download,
            )
            return predictor(prices, horizon)
        return granite_predict

    repo_id = {
        "chronos-bolt-tiny": "amazon/chronos-bolt-tiny",
        "timesfm-2.5": "google/timesfm-2.5-200m-pytorch",
    }[model]
    if not allow_download and not _weights_present(cache_dir, repo_id):
        return None

    def predict(prices, horizon):
        from .forecast import forecast
        result = forecast(
            prices,
            horizon,
            model=model,
            cache_dir=cache_dir,
            device="cpu",
            enabled=True,
            local_files_only=not allow_download,
        )
        return list(result.median)
    return predict


def _weights_present(cache_dir: Path | None, repo_id: str) -> bool:
    if cache_dir is None:
        return False
    folder = Path(cache_dir) / ("models--" + repo_id.replace("/", "--"))
    return folder.is_dir()


def _fmt(value) -> str:
    if value is None:
        return ""
    return f"{value:.4f}"
