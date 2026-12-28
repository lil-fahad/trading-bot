"""Fit on the past, choose on validation, then open the test and final periods once."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import protocol as P
from .dataset import FEATURES

PERIODS = ("train", "validation", "test", "final")


def assign_period(frame: pd.DataFrame) -> pd.Series:
    """Period containing both the decision and its exit; otherwise purged."""

    edges = np.array([P.TRAIN_END, P.VALIDATION_END, P.TEST_END], dtype="datetime64[ns]")

    def bucket(values: pd.Series) -> np.ndarray:
        return np.searchsorted(edges, values.to_numpy(dtype="datetime64[ns]"), side="left")

    start, end = bucket(frame["date"]), bucket(frame["exit_date"])
    names = np.array(PERIODS)[start]
    return pd.Series(np.where(start == end, names, "purged"), index=frame.index)


def baseline_scores(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Rules with nothing to fit. They set the bar a trained model must clear."""

    rng = np.random.default_rng(P.SEED)
    return {
        "random": rng.random(len(frame)),
        "momentum_20d": frame["side_ret20"].fillna(-9).to_numpy(),
        "reversal_5d": (-frame["side_ret5"]).fillna(-9).to_numpy(),
        "cheap_volatility": (-frame["iv_rv20"]).fillna(-99).to_numpy(),
        "volume_surge": frame["volume_ratio"].fillna(-9).to_numpy(),
    }


def model_factories() -> dict:
    return {
        "ridge": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1000.0)),
        "boosted_trees": lambda: HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=500, l2_regularization=10.0,
            random_state=P.SEED,
        ),
    }


def _target(frame: pd.DataFrame) -> np.ndarray:
    # A few contracts gain several thousand percent; unclipped, they are the whole fit.
    return frame["net_return"].clip(-1, 3).to_numpy()


def cohort_returns(frame: pd.DataFrame, scores: np.ndarray, top: int = P.TOP_PICKS) -> pd.Series:
    """Equal-weight net return of each decision day's best-scored contracts."""

    ranked = frame.assign(score=scores).sort_values(["date", "score", "act_symbol", "call_put"], ascending=[True, False, True, True])
    return ranked.groupby("date").head(top).groupby("date")["net_return"].mean()


def interval(values: np.ndarray, samples: int = 5000) -> dict:
    """Mean with a 95% bootstrap interval over decision days, the independent unit."""

    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return {"mean": float(values.mean()) if len(values) else None, "low": None, "high": None, "cohorts": len(values)}
    rng = np.random.default_rng(P.SEED)
    means = values[rng.integers(0, len(values), (samples, len(values)))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high), "cohorts": len(values)}


def score_table(frame: pd.DataFrame, scores: dict[str, np.ndarray]) -> dict:
    everything = frame.groupby("date")["net_return"].mean()
    base_rate = float((frame["net_return"] >= P.BIG_WIN).mean())
    table = {"all_candidates": {"net": interval(everything), "win_rate": float((frame["net_return"] > 0).mean()), "big_win_rate": base_rate}}
    for name, values in scores.items():
        picked = cohort_returns(frame, values)
        rows = frame.assign(score=values).sort_values(["date", "score", "act_symbol", "call_put"], ascending=[True, False, True, True]).groupby("date").head(P.TOP_PICKS)
        table[name] = {
            "net": interval(picked), "vs_all": interval(picked - everything.loc[picked.index]),
            "win_rate": float((rows["net_return"] > 0).mean()), "big_win_rate": float((rows["net_return"] >= P.BIG_WIN).mean()),
        }
    return table


def opportunity_table(frame: pd.DataFrame) -> dict:
    return {
        f">={int(level * 100)}%": {
            "share": float((frame["net_return"] >= level).mean()), "count": int((frame["net_return"] >= level).sum())
        } for level in P.OPPORTUNITY_LEVELS
    }


def probability_report(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Can a +100% outcome be forecast beforehand, and are the odds honest?"""

    model = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=500, l2_regularization=10.0, random_state=P.SEED
    )
    model.fit(train[FEATURES], train["net_return"] >= P.BIG_WIN)
    chance = model.predict_proba(test[FEATURES])[:, 1]
    actual = (test["net_return"] >= P.BIG_WIN).to_numpy(dtype=float)
    base = float((train["net_return"] >= P.BIG_WIN).mean())
    bins = pd.qcut(chance, 10, duplicates="drop")
    grouped = pd.DataFrame({"chance": chance, "actual": actual}).groupby(bins, observed=True).mean()
    return {
        "brier": float(np.mean((chance - actual) ** 2)), "brier_constant": float(np.mean((base - actual) ** 2)),
        "calibration": [{"forecast": round(float(a), 4), "observed": round(float(b), 4)} for a, b in grouped.to_numpy()],
    }


def small_account(frame: pd.DataFrame, scores: np.ndarray) -> dict:
    """Follow the ranking with whole contracts and USD 500. Cash is never negative.

    Positions from one decision day are sold before the next one's are bought:
    the exit of cohort n and the entry of cohort n+1 share a session.
    """

    cash, curve, trades = P.PORTFOLIO_CASH, [P.PORTFOLIO_CASH], []
    ranked = frame.assign(score=scores)
    for day, cohort in ranked.groupby("date", sort=True):
        budget, spent, chosen = cash * P.PORTFOLIO_RISK, 0.0, []
        for row in cohort.sort_values(["score", "act_symbol", "call_put"], ascending=[False, True, True]).itertuples():
            cost = row.entry_ask * P.MULTIPLIER + P.FEE
            quantity = int(budget // cost)
            if quantity < 1 or spent + quantity * cost > cash:
                continue
            chosen.append((row, quantity, cost))
            spent += quantity * cost
            if len(chosen) == P.PORTFOLIO_POSITIONS:
                break
        for row, quantity, cost in chosen:
            pnl = quantity * cost * row.net_return
            cash += pnl
            trades.append({
                "bought": str(row.entry_date.date()), "sold": str(row.exit_date.date()), "symbol": row.act_symbol,
                "type": row.call_put, "strike": float(row.strike), "expiry": str(row.expiration.date()), "contracts": quantity,
                "ask_paid": float(row.entry_ask), "bid_received": float(row.exit_value),
                "exit_source": row.exit_source, "pnl": round(float(pnl), 2),
            })
        curve.append(cash)
    values = np.array(curve)
    wins = [trade["pnl"] for trade in trades if trade["pnl"] > 0]
    losses = [-trade["pnl"] for trade in trades if trade["pnl"] <= 0]
    return {
        "start": P.PORTFOLIO_CASH, "end": round(float(cash), 2), "trades": len(trades),
        "max_drawdown": round(float((1 - values / np.maximum.accumulate(values)).max()), 4),
        "win_rate": round(len(wins) / len(trades), 4) if trades else None,
        "profit_factor": round(sum(wins) / sum(losses), 3) if losses and sum(losses) else None, "log": trades,
    }


def run(frame: pd.DataFrame) -> dict:
    frame = frame.sort_values(["date", "act_symbol", "call_put"]).reset_index(drop=True)
    frame["period"] = assign_period(frame)
    parts = {name: frame[frame["period"] == name].reset_index(drop=True) for name in PERIODS}
    if any(parts[name].empty for name in ("train", "validation", "test")):
        raise ValueError("Train, validation, and test must all contain samples.")
    report: dict = {
        "run_id": P.RUN_ID, "purged": int((frame["period"] == "purged").sum()),
        "periods": {
            name: {"samples": len(part), "cohorts": int(part["date"].nunique()), "symbols": int(part["act_symbol"].nunique()),
                   "first": str(part["date"].min().date()), "last": str(part["date"].max().date())}
            for name, part in parts.items() if len(part)
        },
        "opportunities": {name: opportunity_table(part) for name, part in parts.items() if len(part)},
    }

    fitted = {name: make().fit(parts["train"][FEATURES], _target(parts["train"])) for name, make in model_factories().items()}
    scores = baseline_scores(parts["validation"])
    scores.update({name: model.predict(parts["validation"][FEATURES]) for name, model in fitted.items()})
    report["validation"] = score_table(parts["validation"], scores)
    champion = max(scores, key=lambda name: report["validation"][name]["net"]["mean"])
    report["champion"] = champion

    # Refit on everything known before 2026. Neither later period influences a choice.
    known = pd.concat([parts["train"], parts["validation"]], ignore_index=True)
    fitted = {name: make().fit(known[FEATURES], _target(known)) for name, make in model_factories().items()}
    for name in ("test", "final"):
        part = parts[name]
        if part.empty:
            continue
        scores = baseline_scores(part)
        scores.update({key: model.predict(part[FEATURES]) for key, model in fitted.items()})
        report[name] = score_table(part, scores)
        report[f"{name}_by_side"] = {
            side: interval(rows.groupby("date")["net_return"].mean()) for side, rows in part.groupby("call_put")
        }
        report[f"{name}_account"] = small_account(part, scores[champion])
    check = frame["exit_check"].replace([np.inf, -np.inf], np.nan).dropna()
    report["exit_method_check"] = {
        "contracts": len(check), "median_ratio": float(check.median()), "p10": float(check.quantile(0.1)), "p90": float(check.quantile(0.9)),
    } if len(check) else None
    quoted = parts["test"][parts["test"]["exit_source"] == "quote"].reset_index(drop=True)
    report["test_quoted_exits_only"] = {
        "share": round(len(quoted) / len(parts["test"]), 4), "all_candidates": interval(quoted.groupby("date")["net_return"].mean()),
    }
    report["big_win_model"] = probability_report(known, parts["test"])
    result = report["test"][champion]
    report["passes"] = bool(result["net"]["low"] is not None and result["net"]["low"] > 0 and result["vs_all"]["low"] > 0)
    return report


def render(report: dict) -> str:
    def cell(value: dict) -> str:
        if value["mean"] is None:
            return "n/a"
        band = "" if value["low"] is None else f" ({value['low']:+.1%} to {value['high']:+.1%})"
        return f"{value['mean']:+.1%}{band}"

    lines = [f"# {report['run_id']}", "", "Observed end-of-day quotes: buy at the ask, sell at the bid, with fees. Paper only.", "",
             f"**Champion chosen on 2025: {report['champion']}. Passes on 2026: {'yes' if report['passes'] else 'no'}.**", "",
             "| Period | First | Last | Decision days | Symbols | Contracts |", "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {name} | {row['first']} | {row['last']} | {row['cohorts']} | {row['symbols']} | {row['samples']} |"
              for name, row in report["periods"].items()]
    for name in ("validation", "test", "final"):
        if name not in report:
            continue
        lines += ["", f"## {name}: net return per {P.HOLD_SESSIONS}-session trade", "",
                  "| Ranking | Mean (95% interval) | Against all candidates | Wins | +100% or more |", "| --- | --- | --- | --- | --- |"]
        for key, row in report[name].items():
            lines.append(f"| {key} | {cell(row['net'])} | {cell(row['vs_all']) if 'vs_all' in row else ''} | {row['win_rate']:.1%} | {row['big_win_rate']:.1%} |")
        if f"{name}_by_side" in report:
            lines += ["", "By side: " + ", ".join(f"{side} {cell(value)}" for side, value in report[f"{name}_by_side"].items())]
            account = report[f"{name}_account"]
            lines.append(f"USD {account['start']:.0f} account following {report['champion']}: ends at {account['end']:.2f} after {account['trades']} trades, max drawdown {account['max_drawdown']:.1%}, win rate {account['win_rate']}, profit factor {account['profit_factor']}.")
    lines += ["", "## How often contracts gained", "", "| Period | " + " | ".join(next(iter(report["opportunities"].values()))) + " |",
              "| --- " * (1 + len(P.OPPORTUNITY_LEVELS)) + "|"]
    lines += [f"| {name} | " + " | ".join(f"{cell_['share']:.2%}" for cell_ in row.values()) + " |" for name, row in report["opportunities"].items()]
    quoted = report["test_quoted_exits_only"]
    lines += ["", f"Test exits with the contract's own quote: {quoted['share']:.1%} of trades; all candidates on those alone: {cell(quoted['all_candidates'])}."]
    if report["exit_method_check"]:
        check = report["exit_method_check"]
        lines.append(f"Neighbour pricing checked on {check['contracts']} known bids: median {check['median_ratio']:.3f} of the true bid, 80% within {check['p10']:.3f} to {check['p90']:.3f}.")
    odds = report["big_win_model"]
    lines += ["", f"Forecasting +100% on test: Brier {odds['brier']:.4f} against {odds['brier_constant']:.4f} for a constant.",
              "Calibration (forecast -> observed): " + ", ".join(f"{row['forecast']:.1%} -> {row['observed']:.1%}" for row in odds["calibration"]), ""]
    return "\n".join(lines)
