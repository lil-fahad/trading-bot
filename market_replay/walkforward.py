"""Yearly retraining: every prediction comes from a model fitted only on earlier years.

Fixed before the run (options-training-v1):
- two trades: buying one option, and selling a defined-risk spread;
- the same rankings for both; each takes TOP_PICKS contracts per decision day;
- the champion is the best mean over 2022-2025 across both trades;
- it passes only if its 95% interval is above zero in 2022-2025 and again in 2026.
2026 had already been looked at for bought options, but not for spreads.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import protocol as P
from .dataset import FEATURES
from .experiment import baseline_scores, interval, model_factories

RUN_ID = "options-training-v1"
SELECTION_YEARS, JUDGE_YEAR = (2022, 2023, 2024, 2025), 2026
MIN_TRAIN = 2000


def predict_years(frame: pd.DataFrame, features: list[str], years=(*SELECTION_YEARS, JUDGE_YEAR)) -> tuple[pd.DataFrame, dict]:
    """Out-of-sample scores for each year, with the models of the last fit."""

    parts, fitted = [], {}
    for year in years:
        train = frame[frame["exit_date"] < pd.Timestamp(year, 1, 1)]
        test = frame[frame["date"].dt.year == year].copy()
        if len(train) < MIN_TRAIN or test.empty:
            continue
        target = train["net_return"].clip(-1, 3).to_numpy()
        fitted = {name: make().fit(train[features], target) for name, make in model_factories().items()}
        for name, values in baseline_scores(test).items():
            test[f"score_{name}"] = values
        test["score_rich_volatility"] = test["iv_rv20"].fillna(-9).to_numpy()
        for name, model in fitted.items():
            test[f"score_{name}"] = model.predict(test[features])
        ranks = [test.groupby("date")[f"score_{name}"].rank(pct=True) for name in fitted]
        test["score_blend"] = sum(ranks) / len(ranks)
        parts.append(test)
    if not parts:
        raise ValueError("Not enough history for a walk-forward year.")
    return pd.concat(parts, ignore_index=True), fitted


def policies(scored: pd.DataFrame) -> dict[str, pd.Series]:
    """Mean net return per decision day for each ranking. A day without a trade earns zero."""

    days = sorted(scored["date"].unique())
    out = {"all_candidates": scored.groupby("date")["net_return"].mean().reindex(days)}
    for column in [name for name in scored.columns if name.startswith("score_")]:
        ranked = scored.sort_values(["date", column, "act_symbol", "call_put"], ascending=[True, False, True, True])
        out[column[6:]] = ranked.groupby("date").head(P.TOP_PICKS).groupby("date")["net_return"].mean().reindex(days)
    ranked = scored[scored["score_boosted_trees"] > 0].sort_values(
        ["date", "score_boosted_trees", "act_symbol", "call_put"], ascending=[True, False, True, True])
    out["trees_only_if_positive"] = ranked.groupby("date").head(P.TOP_PICKS).groupby("date")["net_return"].mean().reindex(days).fillna(0.0)
    return out


def summarize(values: pd.Series) -> dict:
    result = interval(values.to_numpy())
    return {**result, "worst_day": float(values.min()), "share_positive": float((values > 0).mean())}


def evaluate(books: dict[str, tuple[pd.DataFrame, list[str]]]) -> tuple[dict, dict]:
    report: dict = {"run_id": RUN_ID, "books": {}}
    models, choice = {}, None
    for book, (frame, features) in books.items():
        scored, models[book] = predict_years(frame, features)
        rows = {}
        for name, values in policies(scored).items():
            years = values.index.year
            rows[name] = {
                "selection": summarize(values[years < JUDGE_YEAR]), "judge": summarize(values[years == JUDGE_YEAR]),
                "by_year": {str(year): round(float(values[years == year].mean()), 4) for year in sorted(set(years))},
            }
            mean = rows[name]["selection"]["mean"]
            if choice is None or mean > choice[0]:
                choice = (mean, book, name)
        report["books"][book] = {
            "samples": len(frame), "scored": len(scored), "win_rate": float((scored["net_return"] > 0).mean()), "policies": rows,
        }
    _, book, name = choice
    row = report["books"][book]["policies"][name]
    report["champion"] = {"book": book, "policy": name}
    report["passes"] = bool(row["selection"]["low"] > 0 and row["judge"]["low"] is not None and row["judge"]["low"] > 0)
    return report, models


def render(report: dict) -> str:
    def cell(row: dict) -> str:
        return "n/a" if row["low"] is None else f"{row['mean']:+.1%} ({row['low']:+.1%} to {row['high']:+.1%})"

    champion = report["champion"]
    lines = [f"# {report['run_id']}", "", "Every figure is out of sample: models were refitted each year on earlier years only. Observed quotes, fees included.", "",
             f"**Champion on 2022-2025: {champion['policy']} on {champion['book']}. Passes: {'yes' if report['passes'] else 'no'}.**"]
    for book, data in report["books"].items():
        lines += ["", f"## {book}", "", f"{data['samples']} trades, {data['scored']} scored out of sample, {data['win_rate']:.1%} profitable.", "",
                  "| Ranking | 2022-2025 mean (95%) | 2026 mean (95%) | By year | Worst day |", "| --- | --- | --- | --- | --- |"]
        for name, row in data["policies"].items():
            years = ", ".join(f"{year[2:]}: {value:+.1%}" for year, value in row["by_year"].items())
            lines.append(f"| {name} | {cell(row['selection'])} | {cell(row['judge'])} | {years} | {min(row['selection']['worst_day'], row['judge']['worst_day']):+.0%} |")
    return "\n".join(lines + [""])
