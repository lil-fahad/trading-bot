"""Offline commands: evaluate, finetune, and an explicit weight download."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .errors import ForecastError
from .evaluate import build_predictors, comparison, load_series_csv, write_report
from .finetune import finetune_from_csv, run_weight_steps
from .settings import DISCLAIMER


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only pretrained forecasts. Nothing here places a trade.")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="Walk-forward comparison. Skips models that are not installed.")
    _add_csv_args(evaluate)
    evaluate.add_argument("--horizons", default="1,5")
    evaluate.add_argument("--min-context", type=int, default=64)
    evaluate.add_argument("--step", type=int)
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--json", type=Path)
    evaluate.add_argument("--finetuned", type=Path)
    evaluate.add_argument("--cache-dir", type=Path, default=Path("models/pretrained"))
    evaluate.add_argument("--allow-download", action="store_true")
    finetune = commands.add_parser("finetune", help="Fit a holdout-safe Chronos-Bolt residual on a local US daily CSV.")
    _add_csv_args(finetune)
    finetune.add_argument("--output", type=Path, required=True)
    finetune.add_argument("--horizon", type=int, default=5)
    finetune.add_argument("--holdout-sessions", type=int, default=20)
    finetune.add_argument("--steps", type=int, default=20)
    finetune.add_argument("--lr", type=float, default=0.05)
    finetune.add_argument("--min-context", type=int, default=40)
    finetune.add_argument("--context", type=int, default=64)
    finetune.add_argument("--update-weights", action="store_true")
    finetune.add_argument("--cache-dir", type=Path, default=Path("models/pretrained"))
    fetch = commands.add_parser("fetch", help="Save public US daily bars (Stooq or yfinance) to a CSV. Not used by the bot.")
    fetch.add_argument("--symbol", required=True, help="US ticker such as AAPL, MSFT, or NVDA")
    fetch.add_argument("--source", choices=("stooq", "yfinance"), default="stooq")
    fetch.add_argument("--output", type=Path, required=True)
    download = commands.add_parser("download", help="Fetch pinned weights into the cache. Not used by the bot.")
    download.add_argument("--model", choices=("chronos-bolt-tiny", "timesfm-2.5"), default="chronos-bolt-tiny")
    download.add_argument("--cache-dir", type=Path, default=Path("models/pretrained"))
    download.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    try:
        if args.command == "evaluate":
            return _evaluate(args)
        if args.command == "finetune":
            return _finetune(args)
        if args.command == "fetch":
            return _fetch(args)
        return _download(args)
    except ForecastError as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _add_csv_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--symbol")
    parser.add_argument("--market", choices=("us",), default="us", help="NYSE cash calendar. Prices are USD.")
    parser.add_argument("--holidays", type=Path)


def _holidays(path: Path | None) -> set[str]:
    if path is None:
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _evaluate(args) -> int:
    horizons = [int(item) for item in args.horizons.split(",") if item.strip()]
    if not horizons:
        raise ForecastError("Pass at least one horizon.")
    series = load_series_csv(args.csv, args.symbol.upper() if args.symbol else None, args.market, _holidays(args.holidays))
    predictors, skipped = build_predictors(
        finetuned=args.finetuned,
        cache_dir=args.cache_dir,
        allow_download=args.allow_download,
    )
    report = comparison(series, horizons, predictors, args.min_context, args.step)
    report["skipped"] = skipped + report["skipped"]
    text = write_report(report, args.output, args.json)
    if args.output is None:
        print(text)
    if not report["rows"]:
        raise ForecastError("No walk-forward rows were scored.")
    return 0


def _finetune(args) -> int:
    trainer = None
    if args.update_weights:
        trainer = _weight_trainer(args.cache_dir, args.steps, args.lr)
    artifact = finetune_from_csv(
        args.csv,
        (args.symbol or "").upper(),
        args.output,
        horizon=args.horizon,
        holdout_sessions=args.holdout_sessions,
        steps=args.steps,
        lr=args.lr,
        min_context=args.min_context,
        context_length=args.context,
        market=args.market,
        holidays=_holidays(args.holidays),
        trainer=trainer,
    )
    print(
        f"Wrote {args.output / 'residual.json'} apply_on={artifact['apply_on']} "
        f"samples={artifact['residual_samples']} holdout_start={artifact['holdout_start_date']}"
    )
    print(DISCLAIMER)
    return 0


def _fetch(args) -> int:
    from .us_data import fetch_us_daily, write_bars_csv
    rows = fetch_us_daily(args.symbol, args.source)
    write_bars_csv(args.output, rows)
    print(f"Wrote {len(rows)} US daily bars for {rows[0]['symbol']} to {args.output}.")
    print(DISCLAIMER)
    return 0


def _download(args) -> int:
    from .adapters import load_chronos_pipeline, load_timesfm_model
    loader = load_chronos_pipeline if args.model == "chronos-bolt-tiny" else load_timesfm_model
    loader(args.cache_dir, args.device, False)
    print(f"Cached {args.model} under {args.cache_dir}.")
    print(DISCLAIMER)
    return 0


class _WeightTrainer:
    weights_updated = True

    def __init__(self, pipeline, steps: int, lr: float):
        self.pipeline = pipeline
        self.steps = steps
        self.lr = lr

    def fit(self, windows, steps: int, lr: float) -> None:
        model = getattr(self.pipeline, "model", self.pipeline)
        run_weight_steps(model, windows, steps, lr, device="cpu")

    def predict(self, prices, horizon):
        from .forecast import forecast
        result = forecast(prices, horizon, pipeline=self.pipeline, enabled=True, clean=False)
        return list(result.median)


def _weight_trainer(cache_dir: Path, steps: int, lr: float) -> _WeightTrainer:
    from .adapters import load_chronos_pipeline
    pipeline = load_chronos_pipeline(cache_dir, "cpu", True)
    return _WeightTrainer(pipeline, steps, lr)


if __name__ == "__main__":
    raise SystemExit(main())
