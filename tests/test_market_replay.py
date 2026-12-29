"""Replay tests on invented quotes. They check mechanics, never market claims."""
from collections import Counter
from datetime import date

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from market_replay import protocol as P
from market_replay.dataset import FEATURES, adjusted_closes, build, clean_chain, label, neighbour_bids, pick_candidates, schedule, stock_features
from market_replay.experiment import assign_period, cohort_returns, interval, run, small_account
from sim_portfolio.market import nyse_sessions

DAY = pd.Timestamp("2026-06-01")


def chain(rows):
    return pd.DataFrame(rows, columns=["act_symbol", "expiration", "strike", "call_put", "bid", "ask", "delta", "vol"]).assign(
        expiration=lambda frame: pd.to_datetime(frame["expiration"]))


def test_untradeable_quotes_are_removed_and_counted():
    counts = Counter()
    good = ("AAPL", "2026-07-01", 100, "Call", 2.0, 2.1, 0.4, 0.3)
    frame = clean_chain(chain([good, good, (*good[:4], 12.75, 12.70, 0.8, 0.5), (*good[:4], 0, 0, 0.1, 0.5), (*good[:4], None, 1, 0.1, 0.5)]), counts)
    assert len(frame) == 1
    assert (counts["crossed"], counts["no_ask"], counts["missing_value"], counts["duplicate"]) == (1, 1, 1, 1)


def test_one_contract_per_side_nearest_the_target():
    rows = [("AAPL", "2026-07-01", strike, kind, 2.0, 2.1, sign * delta, 0.3)
            for kind, sign in (("Call", 1), ("Put", -1)) for strike, delta in ((95, 0.55), (100, 0.41), (105, 0.30))]
    rows += [("WIDE", "2026-07-01", 100, "Call", 1.0, 2.0, 0.4, 0.3), ("SOON", "2026-06-05", 100, "Call", 2.0, 2.1, 0.4, 0.3)]
    picked = pick_candidates(chain(rows), DAY)
    assert sorted(zip(picked["act_symbol"], picked["call_put"], picked["strike"])) == [("AAPL", "Call", 100), ("AAPL", "Put", 100)]


def test_labels_buy_the_ask_sell_the_bid_and_flag_estimates():
    rows = [("AAPL", "2026-07-01", 100, "Call", 2.0, 2.1, 0.4, 0.3), ("MSFT", "2026-07-01", 50, "Put", 2.0, 2.1, -0.4, 0.3),
            ("NVDA", "2026-07-01", 50, "Call", 2.0, 2.1, 0.4, 0.3)]
    entry = chain([(*rows[0][:4], 2.4, 2.5, 0, 0), (*rows[1][:4], 2.4, 2.5, 0, 0), (*rows[2][:4], 1.0, 2.5, 0, 0)])
    exit_ = chain([(*rows[0][:4], 5.0, 5.2, 0, 0)])
    out = label(pick_candidates(chain(rows), DAY), entry, exit_, pd.Series({"AAPL": 105.0, "MSFT": 46.0})).set_index("act_symbol")
    assert out.loc["AAPL", "net_return"] == pytest.approx((500 - 0.65) / (250 + 0.65) - 1)
    assert out.loc["AAPL", "exit_source"] == "quote"
    assert (out.loc["MSFT", "exit_value"], out.loc["MSFT", "exit_source"]) == (4.0, "intrinsic")
    assert not out.loc["NVDA", "filled"]


def test_missing_exit_quotes_use_neighbours_or_are_excluded():
    rows = [("AAPL", "2026-07-01", 100, "Call", 2.0, 2.1, 0.4, 0.3), ("MSFT", "2026-07-01", 50, "Call", 2.0, 2.1, 0.4, 0.3),
            ("NVDA", "2026-07-01", 100, "Call", 2.0, 2.1, 0.4, 0.3)]
    exit_ = chain([("AAPL", "2026-07-01", 95, "Call", 4.0, 4.2, 0, 0), ("AAPL", "2026-07-01", 105, "Call", 1.0, 1.1, 0, 0),
                   ("MSFT", "2026-07-17", 50, "Call", 3.0, 3.1, 0, 0),
                   ("NVDA", "2026-07-01", 105, "Call", 1.0, 1.1, 0, 0), ("NVDA", "2026-07-01", 110, "Call", 0.5, 0.6, 0, 0)])
    out = label(pick_candidates(chain(rows), DAY), chain(rows), exit_, pd.Series({"AAPL": 97.0, "MSFT": 52.0, "NVDA": 101.0})).set_index("act_symbol")
    assert out.loc["AAPL", "exit_source"] == "neighbours" and out.loc["AAPL", "exit_value"] == pytest.approx(2.0)
    assert out.loc["MSFT", "exit_source"] == "untracked" and np.isnan(out.loc["MSFT", "net_return"])
    assert (out.loc["NVDA", "exit_source"], out.loc["NVDA", "exit_value"]) == ("intrinsic", 1.0)


def test_neighbour_pricing_is_close_to_and_below_the_model_price():
    from options_desk import black_scholes
    strikes = np.arange(80, 121, 4.0)
    quotes = chain([("AAPL", "2026-07-01", k, "Call", black_scholes("call", 100, k, 0.08, 0.35).price, 99, 0, 0) for k in strikes])
    middle = strikes[1:-1]
    ratio = neighbour_bids(quotes[quotes["strike"].isin(middle)], quotes, skip_self=True) / quotes[quotes["strike"].isin(middle)]["bid"]
    assert (ratio <= 1.0001).all() and (ratio > 0.8).all()


def test_splits_leave_no_jump():
    days = pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-03"])
    bars = pd.DataFrame({"date": days, "act_symbol": "X", "close": [100.0, 102.0, 10.3], "volume": [1.0, 1.0, 10.0]})
    splits = pd.DataFrame({"act_symbol": ["X"], "ex_date": [days[2]], "to_factor": [10.0], "for_factor": [1.0]})
    raw, adjusted, volume = adjusted_closes(bars, splits)
    assert raw["X"].tolist() == [100.0, 102.0, 10.3]
    assert adjusted["X"].tolist() == pytest.approx([10.0, 10.2, 10.3])
    assert volume["X"].tolist() == [10.0, 10.0, 10.0]


def test_periods_purge_labels_that_cross_a_boundary():
    frame = pd.DataFrame({"date": pd.to_datetime(["2024-12-20", "2024-12-27", "2025-06-02", "2026-11-24", "2026-12-02"]),
                          "exit_date": pd.to_datetime(["2024-12-31", "2025-01-07", "2025-06-10", "2026-12-03", "2026-12-10"])})
    assert assign_period(frame).tolist() == ["train", "purged", "validation", "purged", "final"]


@pytest.fixture(scope="module")
def world():
    """Four symbols, 2023 to December 2026, with prices that carry no signal."""
    rng = np.random.default_rng(1)
    days = [pd.Timestamp(day) for day in nyse_sessions(date(2021, 6, 1), date(2026, 12, 24))]
    symbols = ["SPY", "AAA", "BBB", "CCC"]
    close = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(days), 4)), axis=0)), index=days, columns=symbols)
    volume = pd.DataFrame(1e6 * np.exp(rng.normal(0, 0.3, (len(days), 4))), index=days, columns=symbols)
    first = days.index(pd.Timestamp("2023-01-03"))
    sessions = days[first:]

    def load(day):
        rows = []
        for symbol in symbols:
            spot = close.loc[day, symbol]
            for month in pd.date_range("2023-01-01", "2027-06-01", freq="MS"):
                if 0 < (month - day).days < 60:
                    for strike in range(max(1, int(spot * 0.6)), int(spot * 1.5) + 2):
                        for kind, sign in (("Call", 1), ("Put", -1)):
                            mid = max(sign * (spot - strike), 0) + 2.5 * np.exp(-abs(spot - strike) / 8)
                            delta = sign / (1 + np.exp(-sign * (spot - strike) / 5))
                            rows.append((symbol, month, strike, kind, round(mid * 0.98, 2), round(mid * 1.02, 2), delta, 0.3))
        return chain(rows)
    return sessions, load, close, volume


def make(world, sessions=None, close=None):
    base_sessions, load, base_close, volume = world
    close = base_close if close is None else close
    used = sessions or base_sessions
    # Like the real archive: Monday, Wednesday, Friday until 2025, then daily.
    observed = {day for day in used if day.year >= 2025 or day.dayofweek in (0, 2, 4)}
    return build(schedule(used, observed), load, close, stock_features(close, volume.reindex_like(close)), {})


def test_schedule_chains_sales_into_purchases_and_skips_gaps():
    sessions = [pd.Timestamp(day) for day in nyse_sessions(date(2024, 1, 2), date(2024, 6, 28))]
    observed = {day for day in sessions if day.dayofweek in (0, 2, 4) and not pd.Timestamp("2024-03-01") <= day <= pd.Timestamp("2024-04-01")}
    plan = schedule(sessions, observed)
    place = {day: index for index, day in enumerate(sessions)}
    for decision, entry, exit_ in plan:
        assert 1 <= place[entry] - place[decision] <= P.MAX_ENTRY_DELAY
        assert P.HOLD_SESSIONS <= place[exit_] - place[entry] <= P.MAX_HOLD
        assert {decision, entry, exit_} <= observed
    assert all(later[1] >= earlier[2] for earlier, later in zip(plan, plan[1:]))
    assert sum(later[1] == earlier[2] for earlier, later in zip(plan, plan[1:])) >= len(plan) - 3


def test_future_prices_cannot_change_features(world):
    sessions, _, close, _ = world
    cut = sessions[300]
    changed = close.copy()
    changed.loc[changed.index > cut] *= 3
    before, _ = make(world, sessions[:340])
    after, _ = make(world, sessions[:340], changed)
    left, right = (frame[frame["date"] <= cut][["date", "act_symbol", "call_put", *FEATURES]].reset_index(drop=True) for frame in (before, after))
    assert len(left) > 100
    pd.testing.assert_frame_equal(left, right)


def test_whole_experiment_finds_no_edge_in_noise(world):
    frame, counts = make(world)
    report = run(frame)
    assert set(report["periods"]) == {"train", "validation", "test", "final"}
    assert not report["passes"]
    assert (frame["entry_date"] > frame["date"]).all() and (frame["exit_date"] > frame["entry_date"]).all()
    assert counts["unfilled"] + len(frame) + counts["no_outcome"] == counts["candidates"]
    account = report["test_account"]
    assert account["end"] == pytest.approx(500 + sum(trade["pnl"] for trade in account["log"]), abs=0.05 * len(account["log"]))


def test_account_never_spends_more_than_it_has():
    frame = pd.DataFrame({
        "date": DAY, "act_symbol": list("ABCDE"), "call_put": "Call", "strike": 10.0, "expiration": DAY, "entry_date": DAY, "exit_date": DAY,
        "entry_ask": [0.5, 0.9, 0.4, 3.0, 0.45], "exit_value": 0.0, "exit_source": "quote", "net_return": -1.0})
    result = small_account(frame, np.array([5, 4, 3, 2, 1.0]))
    assert [trade["symbol"] for trade in result["log"]] == ["A", "B", "C", "E"]
    assert 0 < result["end"] == pytest.approx(500 - 50.65 - 90.65 - 2 * 40.65 - 2 * 45.65, abs=0.01)


def test_interval_and_ranking_are_deterministic():
    values = np.linspace(-1, 1, 50)
    assert interval(values) == interval(values)
    frame = pd.DataFrame({"date": DAY, "act_symbol": ["B", "A"], "call_put": "Call", "net_return": [1.0, 0.0]})
    assert cohort_returns(frame, np.array([1.0, 1.0]), top=1).iloc[0] == 0.0


def test_spread_sells_the_bid_buys_the_ask_and_closes_the_reverse():
    from market_replay.spreads import label_spreads, pick_spreads
    day = [("AAPL", "2026-07-01", 95, "Put", 2.0, 2.1, -0.30, 0.3), ("AAPL", "2026-07-01", 90, "Put", 0.9, 1.0, -0.15, 0.3)]
    pairs = pick_spreads(chain(day), DAY)
    assert pairs[["strike", "long_strike", "width", "credit"]].iloc[0].tolist() == [95, 90, 5, 1.0]
    risk = (5 - 1.0) * 100 + 2.6

    def outcome(rows):
        return label_spreads(pairs, chain(day), chain(rows)).iloc[0]

    won = outcome([("AAPL", "2026-07-01", 95, "Put", 0.5, 0.6, 0, 0), ("AAPL", "2026-07-01", 90, "Put", 0.1, 0.2, 0, 0)])
    assert won["net_return"] == pytest.approx(((1.0 - 0.5) * 100 - 2.6) / risk) and won["exit_source"] == "quote"
    lost = outcome([("AAPL", "2026-07-01", 95, "Put", 30, 31, 0, 0), ("AAPL", "2026-07-01", 90, "Put", 24, 25, 0, 0)])
    assert lost["net_return"] == -1.0
    # Short strike deeper in the money than any quote: assume the full loss.
    gone = outcome([("AAPL", "2026-07-01", 80, "Put", 1, 1.1, 0, 0), ("AAPL", "2026-07-01", 85, "Put", 3, 3.1, 0, 0)])
    assert gone["net_return"] == -1.0 and gone["exit_source"] == "estimated"
    assert np.isnan(outcome([("AAPL", "2026-07-17", 95, "Put", 1, 1.1, 0, 0)])["net_return"])
    assert outcome([("MSFT", "2026-07-01", 95, "Put", 1, 1.1, 0, 0)])["net_return"] == -1.0


def test_unquoted_asks_are_never_below_the_curve():
    from market_replay.spreads import costly_asks
    from options_desk import black_scholes
    grid = np.arange(80, 121, 1.0)
    price = {k: black_scholes("call", 100, k, 0.08, 0.35).price for k in grid}
    quotes = chain([("AAPL", "2026-07-01", k, "Call", 0, price[k], 0, 0) for k in grid[4:33:4]])
    wanted = chain([("AAPL", "2026-07-01", k, "Call", 0, 0, 0, 0) for k in grid])
    estimate = costly_asks(wanted, quotes)
    known = ~np.isnan(estimate)
    assert np.isnan(estimate[:4]).all() and known[4:].all()
    assert (estimate[known] >= np.array([price[k] for k in grid])[known] - 1e-9).all()


def test_yearly_training_finds_nothing_in_noise_and_something_when_it_is_there(world):
    from market_replay import walkforward
    from market_replay.spreads import EXTRA_FEATURES, build_spreads
    sessions, load, close, volume = world
    observed = {day for day in sessions if day.year >= 2025 or day.dayofweek in (0, 2, 4)}
    spreads, counts = build_spreads(schedule(sessions, observed), load, close, stock_features(close, volume), {})
    assert len(spreads) + counts["exit_untracked"] == counts["candidates"] - counts["unfilled"]
    assert spreads["net_return"].min() >= -1.0

    rng = np.random.default_rng(5)
    days = pd.date_range("2020-01-06", "2026-12-07", freq="W-MON").repeat(60)
    fake = pd.DataFrame({name: rng.normal(size=len(days)) for name in FEATURES + EXTRA_FEATURES})
    fake = fake.assign(date=days, exit_date=days + pd.Timedelta(days=8), act_symbol=[f"S{i % 60:02d}" for i in range(len(days))], call_put="Call")
    noise = fake.assign(net_return=rng.normal(-0.05, 0.4, len(days)))
    signal = fake.assign(net_return=noise["net_return"] + 0.25 * fake["ret20"])
    assert not walkforward.evaluate({"noise": (noise, FEATURES)})[0]["passes"]
    report, models = walkforward.evaluate({"noise": (noise, FEATURES), "signal": (signal, FEATURES)})
    assert report["passes"] and report["champion"]["book"] == "signal" and set(models["signal"]) == {"ridge", "boosted_trees"}


def test_training_never_uses_the_year_it_predicts():
    from market_replay import walkforward
    rng = np.random.default_rng(6)
    days = pd.date_range("2020-01-06", "2023-12-18", freq="W-MON").repeat(40)
    frame = pd.DataFrame({name: rng.normal(size=len(days)) for name in FEATURES}).assign(
        date=days, exit_date=days + pd.Timedelta(days=8), act_symbol=[f"S{i % 40:02d}" for i in range(len(days))], call_put="Call",
        net_return=rng.normal(size=len(days)))
    changed = frame.copy()
    changed.loc[changed["exit_date"] >= "2023-01-01", "net_return"] = 9.0
    first, second = (walkforward.predict_years(data, FEATURES, (2022, 2023))[0] for data in (frame, changed))
    pd.testing.assert_series_equal(first["score_ridge"], second["score_ridge"])
    pd.testing.assert_series_equal(first["score_boosted_trees"], second["score_boosted_trees"])


def test_cost_levels_match_the_replay_labels_at_full_gap(world):
    from market_replay import costs
    from market_replay.spreads import build_spreads
    sessions, load, close, volume = world
    plan = schedule(sessions[:200], {day for day in sessions[:200] if day.dayofweek in (0, 2, 4)})
    stock = stock_features(close, volume)
    bought, _ = build(plan, load, close, stock, {})
    sold, _ = build_spreads(plan, load, close, stock, {})
    for frame, returns in ((bought, costs.bought_return), (sold, costs.spread_return)):
        quoted = frame[frame["exit_source"] == "quote"]
        assert len(quoted) > 10
        np.testing.assert_allclose(returns(quoted, 1.0), quoted["net_return"])
        assert (returns(quoted, 0.0) >= returns(quoted, 0.5) - 1e-12).all() and (returns(quoted, 0.5) >= returns(quoted, 1.0) - 1e-12).all()


def test_liquidity_rank_uses_only_the_past(world):
    from market_replay.costs import dollar_volume_rank
    _, _, close, volume = world
    changed = volume.copy()
    changed.iloc[500:] *= [100, 1, 1, 1]
    pd.testing.assert_frame_equal(dollar_volume_rank(close, volume).iloc[:500], dollar_volume_rank(close, changed).iloc[:500])


def test_cost_study_reports_both_books(world):
    from market_replay import costs
    from market_replay.spreads import EXTRA_FEATURES, build_spreads
    sessions, load, close, volume = world
    plan = schedule(sessions, {day for day in sessions if day.dayofweek in (0, 2, 4)})
    stock = stock_features(close, volume)
    from market_replay import walkforward
    original, walkforward.MIN_TRAIN = walkforward.MIN_TRAIN, 100
    try:
        bought, _ = build(plan, load, close, stock, {})
        sold, _ = build_spreads(plan, load, close, stock, {})
        report = costs.study({"bought options": (bought, FEATURES, costs.bought_return),
                              "credit spreads": (sold, FEATURES + EXTRA_FEATURES, costs.spread_return)}, costs.dollar_volume_rank(close, volume))
    finally:
        walkforward.MIN_TRAIN = original
    # Options here never decay, so buying them can truly pay; only the rule is checked.
    for book, rows in report["books"].items():
        for name, row in rows.items():
            full = row["full gap"]
            expected = bool(full["selection"] and full["judge"] and min(full["selection"]["low"], full["judge"]["low"]) > 0)
            assert (f"{book} / {name}" in report["passes"]) is expected
            for period in ("selection", "judge"):
                if full[period]:
                    assert row["midpoint"][period]["mean"] >= row["half gap"][period]["mean"] >= full[period]["mean"]
    assert "Full gap" in costs.render(report)


def test_closing_quotes_are_never_better_than_the_market():
    from market_replay.liquid import closing_quotes
    exit_ = chain([("SPY", "2026-07-01", 95, "Call", 6.0, 6.1, 0, 0), ("SPY", "2026-07-01", 100, "Call", 2.0, 2.1, 0, 0)])
    legs = chain([("SPY", "2026-07-01", 100, "Call", 0, 0, 0, 0), ("SPY", "2026-07-01", 97.5, "Call", 0, 0, 0, 0),
                  ("SPY", "2026-07-01", 90, "Call", 0, 0, 0, 0), ("SPY", "2026-07-17", 95, "Call", 0, 0, 0, 0)])
    out = closing_quotes(legs, exit_, pd.Series({"SPY": 101.0}))
    assert out["quoted"].tolist() == [True, False, False, False]
    assert out.loc[1, "bid"] == pytest.approx(12 ** 0.5) and out.loc[1, "ask"] == pytest.approx(4.1)
    assert (out.loc[2, "bid"], out.loc[2, "ask"]) == (11.0, 11.0)
    assert out.loc[3, ["bid", "ask"]].isna().all()


def test_liquid_study_opens_on_its_own_snapshot_and_keeps_only_top_names(world, monkeypatch):
    from market_replay import liquid, walkforward
    from market_replay.costs import dollar_volume_rank
    sessions, load, close, volume = world
    monkeypatch.setattr(liquid, "LIQUID_NAMES", 2)
    monkeypatch.setattr(walkforward, "MIN_TRAIN", 50)
    plan = liquid.schedule_fortnights(sessions, {day for day in sessions if day.dayofweek in (0, 2, 4)})
    assert all(14 <= (end - start).days <= 17 for start, end in plan) and all(a[1] <= b[0] for a, b in zip(plan, plan[1:]))
    ranks = dollar_volume_rank(close, volume)
    books, counts = liquid.build_liquid(plan, load, close, stock_features(close, volume), ranks, {})
    for book, frame in books.items():
        assert (frame["date"] == frame["entry_date"]).all() and (frame["exit_date"] > frame["date"]).all()
        assert all(ranks.loc[row.date, row.act_symbol] <= 2 for row in frame.itertuples())
        assert counts[f"{book}: opened"] == len(frame) + counts[f"{book}: expiry not followed"]
        assert (frame["net_return"] >= -1).all()
    report = liquid.study_liquid(books)
    assert set(report["books"]) == {"bought options", "credit spreads"}
