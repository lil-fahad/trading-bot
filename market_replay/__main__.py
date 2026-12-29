"""Export chains from local Dolt clones, build the dataset, and run the experiment."""

from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from sim_portfolio.market import nyse_sessions

from .dataset import adjusted_closes, build, schedule, stock_features
from .costs import bought_return, dollar_volume_rank, spread_return, study
from .costs import render as render_costs
from .dataset import FEATURES
from .experiment import render, run
from .liquid import build_liquid, schedule_fortnights, study_liquid
from .spreads import EXTRA_FEATURES, build_spreads
from .walkforward import evaluate
from .walkforward import render as render_training


def export(clone: Path, sql: str, target: Path) -> Path:
    """One SQL statement to CSV. A failed export never leaves a usable file behind."""

    if not target.is_file():
        partial = target.with_suffix(".partial")
        with partial.open("wb") as handle:
            subprocess.run(["dolt", "sql", "-r", "csv", "-q", sql], cwd=clone, stdout=handle, check=True)
        partial.replace(target)
    return target


class Chains:
    """Chains by session, read a month at a time and kept for two months."""

    def __init__(self, clone: Path, work: Path, wanted: list[pd.Timestamp]) -> None:
        self.clone, self.work, self.months = clone, work, {}
        self.wanted: dict[str, list[str]] = {}
        for day in wanted:
            self.wanted.setdefault(day.strftime("%Y-%m"), []).append(day.strftime("%Y-%m-%d"))

    def __call__(self, day: pd.Timestamp) -> pd.DataFrame:
        month = day.strftime("%Y-%m")
        if month not in self.months:
            days = ",".join(f"'{value}'" for value in self.wanted[month])
            path = export(self.clone, "SELECT date,act_symbol,expiration,strike,call_put,bid,ask,delta,vol "
                          f"FROM option_chain WHERE date IN ({days})", self.work / f"chain-{month}.csv")
            frame = pd.read_csv(path, dtype={"act_symbol": str, "call_put": "category"}, keep_default_na=False,
                                na_values={"bid": [""], "ask": [""], "delta": [""], "vol": [""]}, parse_dates=["date", "expiration"])
            self.months[month] = {key: rows.drop(columns="date") for key, rows in frame.groupby("date")}
            for old in sorted(self.months)[:-2]:
                del self.months[old]
        return self.months[month][day].copy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="market_replay", description=__doc__)
    parser.add_argument("--options", type=Path, required=True, help="Clone of post-no-preference/options")
    parser.add_argument("--stocks", type=Path, required=True, help="Clone of post-no-preference/stocks")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study", choices=["all", "costs", "liquid"], default="all", help="Run one study instead of everything")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2019, 6, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 24))
    args = parser.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    def log(text: str) -> None:
        print(text, file=sys.stderr, flush=True)

    sessions = [pd.Timestamp(day) for day in nyse_sessions(args.start, args.end)]
    listed = pd.read_csv(export(args.options, f"SELECT DISTINCT date FROM option_chain WHERE date BETWEEN '{args.start}' AND '{args.end}'",
                                args.work / "days.csv"), parse_dates=["date"])["date"]
    plan = schedule(sessions, set(listed))
    log(f"{len(listed)} observation days, {len(plan)} trades scheduled from {plan[0][0].date()} to {plan[-1][0].date()}")
    chains = Chains(args.options, args.work, sorted({day for step in plan for day in step}))
    # Filtering here is far quicker than sending the database thousands of names.
    path = export(args.stocks, "SELECT date,act_symbol,close,volume FROM ohlcv WHERE date>='2018-01-01'", args.work / "bars.csv")
    # Names from throughout the history, so companies that later left are kept.
    symbols = {"SPY"}.union(*(chains(step[0])["act_symbol"] for step in plan[::12]))
    chains.months.clear()
    tables = pd.read_csv(path, dtype={"act_symbol": str}, keep_default_na=False, na_values={"close": [""], "volume": [""]},
                         parse_dates=["date"], chunksize=2_000_000)
    bars = pd.concat([table[table["act_symbol"].isin(symbols)] for table in tables], ignore_index=True)
    log(f"{len(symbols)} symbols, {len(bars)} daily bars")
    splits = pd.read_csv(export(args.stocks, "SELECT act_symbol,ex_date,to_factor,for_factor FROM split WHERE ex_date>='2018-01-01'",
                                args.work / "splits.csv"), dtype={"act_symbol": str}, keep_default_na=False, parse_dates=["ex_date"])
    bars = bars[(bars["close"] > 0) & bars["date"].isin([pd.Timestamp(d) for d in nyse_sessions(date(2018, 1, 1), args.end)])]
    raw, adjusted, volume = adjusted_closes(bars, splits)
    log(f"stock table {raw.shape}")
    split_dates = splits.groupby("act_symbol")["ex_date"].apply(list).to_dict()
    stock = stock_features(adjusted, volume)
    if args.study in {"all", "liquid"}:
        ranks = dollar_volume_rank(adjusted, volume)
        fortnights = schedule_fortnights(sessions, set(listed))
        liquid_chains = Chains(args.options, args.work / "liquid", sorted({day for step in fortnights for day in step}))
        (args.work / "liquid").mkdir(exist_ok=True)
        books, liquid_counts = build_liquid(fortnights, liquid_chains, raw, stock, ranks, split_dates, log)
        print("LIQUID_COUNTS", json.dumps(dict(liquid_counts)), flush=True)
        liquid = study_liquid(books)
        liquid["counts"] = dict(liquid_counts)
        (args.output / "liquid.json").write_text(json.dumps(liquid, indent=2) + "\n", encoding="utf-8")
        (args.output / "liquid.md").write_text(render_costs(liquid), encoding="utf-8")
        print(render_costs(liquid))
        print("LIQUID_QUOTED_ONLY", json.dumps(liquid["quoted_only"]))
        print("LIQUID_NAMES", books["bought options"].groupby(books["bought options"]["date"].dt.year)["act_symbol"].nunique().to_dict(),
              books["bought options"]["act_symbol"].value_counts().head(25).to_dict())
        if args.study == "liquid":
            return 0
        chains.months.clear()
    frame, counts = build(plan, chains, raw, stock, split_dates, log)
    chains.months.clear()
    spreads, spread_counts = build_spreads(plan, chains, raw, stock, split_dates, log)
    costs = study({"bought options": (frame, FEATURES, bought_return),
                   "credit spreads": (spreads, FEATURES + EXTRA_FEATURES, spread_return)}, dollar_volume_rank(adjusted, volume))
    costs["spread_data_quality"] = dict(spread_counts)
    (args.output / "costs.json").write_text(json.dumps(costs, indent=2) + "\n", encoding="utf-8")
    (args.output / "costs.md").write_text(render_costs(costs), encoding="utf-8")
    print(render_costs(costs))
    if args.study == "costs":
        return 0
    training, models = evaluate({"bought options": (frame, FEATURES), "credit spreads": (spreads, FEATURES + EXTRA_FEATURES)})
    training["spread_data_quality"] = dict(spread_counts)
    (args.output / "training.json").write_text(json.dumps(training, indent=2) + "\n", encoding="utf-8")
    (args.output / "training.md").write_text(render_training(training), encoding="utf-8")
    # Pickles run code when loaded: open only a file you built yourself.
    with (args.output / "models.pkl").open("wb") as handle:
        pickle.dump({"run_id": training["run_id"], "passes": training["passes"], "models": models}, handle)
    print(render_training(training))
    print("SPREAD_QUALITY", json.dumps(training["spread_data_quality"]))
    report = run(frame)
    report["data_quality"] = dict(counts)
    report["source"] = "DoltHub post-no-preference/options and /stocks, observed end-of-day quotes"
    (args.output / "replay.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    text = render(report)
    (args.output / "replay.md").write_text(text, encoding="utf-8")
    print(text)
    print("DATA_QUALITY", json.dumps(report["data_quality"]))
    for name in ("test", "final"):
        for trade in report.get(f"{name}_account", {}).get("log", [])[-12:]:
            print("TRADE", name, json.dumps(trade))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
