"""Export chains from local Dolt clones, build the dataset, and run the experiment."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from sim_portfolio.market import nyse_sessions
from strategy_lab.strategies import session_ordinal

from . import protocol as P
from .dataset import adjusted_closes, build, stock_features
from .experiment import render, run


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

    def __call__(self, day: pd.Timestamp) -> pd.DataFrame | None:
        month = day.strftime("%Y-%m")
        if month not in self.months:
            days = ",".join(f"'{value}'" for value in self.wanted[month])
            path = export(self.clone, "SELECT date,act_symbol,expiration,strike,call_put,bid,ask,delta,vol "
                          f"FROM option_chain WHERE date IN ({days})", self.work / f"chain-{month}.csv")
            frame = pd.read_csv(path, dtype={"act_symbol": str, "call_put": "category"}, keep_default_na=False,
                                na_values={"bid": [""], "ask": [""], "delta": [""], "vol": [""]}, parse_dates=["date", "expiration"])
            path.unlink()
            self.months[month] = {key: rows.drop(columns="date") for key, rows in frame.groupby("date")}
            for old in sorted(self.months)[:-2]:
                del self.months[old]
        chain = self.months[month].get(day)
        return None if chain is None else chain.copy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="market_replay", description=__doc__)
    parser.add_argument("--options", type=Path, required=True, help="Clone of post-no-preference/options")
    parser.add_argument("--stocks", type=Path, required=True, help="Clone of post-no-preference/stocks")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2019, 2, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 24))
    args = parser.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    def log(text: str) -> None:
        print(text, file=sys.stderr, flush=True)

    sessions = [pd.Timestamp(day) for day in nyse_sessions(args.start, args.end)]

    def ordinal(day: pd.Timestamp) -> int:
        return session_ordinal(day.date())

    # Decisions fall on remainder 0; entries and exits both fall on remainder 1.
    assert P.HOLD_SESSIONS % P.CYCLE == 0
    chains = Chains(args.options, args.work, [day for day in sessions if ordinal(day) % P.CYCLE in (0, 1)])
    listed = pd.read_csv(export(args.options, "SELECT DISTINCT act_symbol FROM option_chain WHERE date IN "
                                f"({','.join(repr(str(day.date())) for day in sessions[::60])})", args.work / "symbols.csv"),
                         dtype=str, keep_default_na=False)["act_symbol"]
    log(f"{len(listed)} symbols seen in the archive")
    names = ",".join(f"'{symbol}'" for symbol in sorted({*listed, "SPY"}))
    bars = pd.read_csv(export(args.stocks, f"SELECT date,act_symbol,close,volume FROM ohlcv WHERE date>='2017-06-01' AND act_symbol IN ({names})",
                              args.work / "bars.csv"), dtype={"act_symbol": str}, keep_default_na=False, na_values={"close": [""], "volume": [""]}, parse_dates=["date"])
    splits = pd.read_csv(export(args.stocks, "SELECT act_symbol,ex_date,to_factor,for_factor FROM split WHERE ex_date>='2017-06-01'",
                                args.work / "splits.csv"), dtype={"act_symbol": str}, keep_default_na=False, parse_dates=["ex_date"])
    bars = bars[(bars["close"] > 0) & bars["date"].isin([pd.Timestamp(d) for d in nyse_sessions(date(2017, 6, 1), args.end)])]
    raw, adjusted, volume = adjusted_closes(bars, splits)
    log(f"stock table {raw.shape}")
    split_dates = splits.groupby("act_symbol")["ex_date"].apply(list).to_dict()
    frame, counts = build(sessions, chains, raw, stock_features(adjusted, volume), split_dates, ordinal, log)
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
