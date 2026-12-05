"""Fine-tune hook for Chronos-Bolt on local US daily CSVs (AAPL, MSFT, NVDA, and so on).

The default artifact is a few SGD steps of a residual head. Optional weight
updates run only when the caller passes a trainer or `--update-weights`.
The holdout tail is never a training target. This module does not trade.
"""
from __future__ import annotations

import json
from pathlib import Path

from .errors import ForecastDependencyError, ForecastError
from .preprocess import load_price_csv, session_frame
from .residual import apply_residual, context_features, fit_residual_head
from .settings import CHRONOS_MODEL_ID, CHRONOS_REVISION, DISCLAIMER


def iter_train_windows(prices: list[float], holdout_start: int, horizon: int, min_context: int, context_length: int):
    """Yield (origin, context, target) with every target index strictly before the holdout."""
    if horizon < 1 or min_context < 1 or context_length < 1:
        raise ForecastError("horizon, min_context, and context_length must be positive.")
    last_origin = holdout_start - horizon
    origin = min_context
    while origin <= last_origin:
        if origin + horizon > holdout_start:
            raise ForecastError("A training window reached the holdout.")
        start = max(0, origin - context_length)
        context = list(prices[start:origin])
        target = list(prices[origin:origin + horizon])
        if not target or origin + len(target) > holdout_start:
            raise ForecastError("A training target overlapped the holdout.")
        yield origin, context, target
        origin += 1


def collect_residual_samples(prices, holdout_start, horizon, min_context, context_length, predict):
    samples = []
    for _origin, context, target in iter_train_windows(prices, holdout_start, horizon, min_context, context_length):
        features = context_features(context)
        if features is None:
            continue
        baseline = list(predict(context, horizon))
        if len(baseline) != horizon:
            raise ForecastError("The baseline forecast length does not match the horizon.")
        samples.append((features, target[-1] - baseline[-1]))
    return samples


def run_weight_steps(model, windows, steps: int, lr: float, device: str = "cpu") -> None:
    """A few Adam steps on a Chronos-Bolt module. Not used by the test suite's real weights."""
    try:
        import torch
    except ImportError as exc:
        raise ForecastDependencyError(
            "Weight updates need the Chronos-Bolt extra and PyTorch. The residual head does not."
        ) from exc
    parameters = [item for item in model.parameters() if getattr(item, "requires_grad", True)]
    if not parameters:
        raise ForecastError("The model has no trainable parameters.")
    model.train()
    optimizer = torch.optim.Adam(parameters, lr=lr)
    usable = list(windows)
    if not usable:
        raise ForecastError("There are no pre-holdout windows to train on.")
    for step in range(steps):
        context, target = usable[step % len(usable)]
        context_tensor = torch.tensor(context, dtype=torch.float32, device=device).unsqueeze(0)
        target_tensor = torch.tensor(target, dtype=torch.float32, device=device)
        optimizer.zero_grad()
        output = model(context=context_tensor)
        quantiles = output.quantile_preds
        median_index = quantiles.shape[1] // 2
        predicted = quantiles[0, median_index, : target_tensor.numel()]
        loss = torch.nn.functional.l1_loss(predicted, target_tensor)
        loss.backward()
        optimizer.step()
    model.eval()


def run_finetune(
    rows: list[dict],
    *,
    symbol: str,
    output: Path,
    horizon: int = 5,
    holdout_sessions: int = 20,
    steps: int = 20,
    lr: float = 0.05,
    min_context: int = 40,
    context_length: int = 64,
    market: str = "us",
    holidays: set[str] | None = None,
    trainer=None,
) -> dict:
    frame = session_frame(rows, market=market, holidays=holidays)
    prices = list(frame.closes)
    if holdout_sessions < horizon or len(prices) < holdout_sessions + min_context + horizon:
        raise ForecastError("Not enough sessions to keep a strict holdout.")
    holdout_start = len(prices) - holdout_sessions
    windows = [(context, target) for _origin, context, target in iter_train_windows(
        prices, holdout_start, horizon, min_context, context_length
    )]
    apply_on = "naive"
    weights_updated = False
    if trainer is not None:
        trainer.fit(windows, steps=steps, lr=lr)
        predict = trainer.predict
        apply_on = "chronos-bolt"
        weights_updated = bool(getattr(trainer, "weights_updated", False))
    else:
        predict = _naive_path
    samples = collect_residual_samples(prices, holdout_start, horizon, min_context, context_length, predict)
    weights = fit_residual_head(samples, steps=steps, lr=lr)
    artifact = {
        "format": "pretrained-forecast-residual-v1",
        "base_model_id": CHRONOS_MODEL_ID,
        "base_revision": CHRONOS_REVISION,
        "apply_on": apply_on,
        "weights_updated": weights_updated,
        "market": market,
        "symbol": symbol,
        "horizon": horizon,
        "steps": steps,
        "lr": lr,
        "holdout_sessions": holdout_sessions,
        "holdout_start_index": holdout_start,
        "holdout_start_date": frame.dates[holdout_start],
        "train_sessions": holdout_start,
        "train_windows": len(windows),
        "residual_samples": len(samples),
        "feature_names": ["bias", "rsi", "macd_hist", "bb_percent_b"],
        "weights": list(weights),
        "disclaimer": DISCLAIMER,
    }
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "residual.json").write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return artifact


def load_artifact(path: Path) -> dict:
    file_path = Path(path)
    if file_path.is_dir():
        file_path = file_path / "residual.json"
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    if payload.get("format") != "pretrained-forecast-residual-v1":
        raise ForecastError("Unrecognised fine-tune artifact.")
    return payload


def corrected_median(prices: list[float], median: list[float], artifact: dict) -> list[float]:
    weights = tuple(artifact["weights"])
    features = context_features(prices)
    adjusted = list(median)
    adjusted[-1] = apply_residual(adjusted[-1], features, weights)
    return adjusted


def finetune_from_csv(csv_path: Path, symbol: str, output: Path, **kwargs) -> dict:
    return run_finetune(load_price_csv(csv_path, symbol), symbol=symbol, output=output, **kwargs)


def _naive_path(prices: list[float], horizon: int) -> list[float]:
    return [float(prices[-1])] * horizon
