"""Daily desk on invented quotes. Checks mechanics, not profitability."""
import asyncio
from types import SimpleNamespace

import httpx
import pytest

from telegram_bridge import commands
from telegram_bridge import daily_options as d
from telegram_bridge.storage import Store

OWNER = 111
DAYS = ["2026-06-01", "2026-06-02", "2026-06-10", "2026-06-16", "2026-06-17"]


class Quotes:
    def __init__(self):
        self.rows, self.price, self.split, self.missing, self.calls = {}, {}, [], set(), 0

    async def latest_day(self):
        return self.day

    async def chain(self, symbol, day):
        self.calls += 1
        if (symbol, day) in self.missing:
            raise d.DailyOptionsError("DoltHub query failed (Timeout).")
        return [dict(row) for row in self.rows.get((symbol, day), [])]

    async def closes(self, symbols, days):
        # Rising unless a price is set: today's close is above every earlier one.
        return {(s, day): self.price.get((s, day), 100 + int(day.replace("-", "")) / 1e7) for s in symbols for day in days}

    async def splits(self, symbols, since):
        return self.split

    async def close(self):
        pass


def row(bid, ask, strike=100.0, kind="call", expiry="2026-06-29", delta=0.4):
    return {"expiry": expiry, "kind": kind, "strike": strike, "bid": bid, "ask": ask, "delta": delta, "iv": 0.2}


@pytest.fixture
def desk(tmp_path):
    store, sent = Store(tmp_path / "d.sqlite3"), []
    store.owns_lease = lambda owner: True

    async def send(chat, text, *_, **__):
        sent.append((chat, text))

    bridge = SimpleNamespace(config=SimpleNamespace(allowed_chat_ids=(OWNER,)), store=store, owner="t", poll_error=None,
                             last_poll_ok=None, stop=asyncio.Event(), send=send)
    made = d.DailyOptionsDesk(bridge, Quotes())
    made.sent = sent
    made.set_running(OWNER, True)
    return made


def step(desk, day):
    return asyncio.run(desk.step(day))


def opened(desk):
    desk.quotes.rows = {("SPY", DAYS[0]): [row(2.40, 2.45)], ("SPY", DAYS[1]): [row(2.90, 3.00)]}
    step(desk, DAYS[0])
    assert [t["symbol"] for t in desk.trades("pending")] == ["SPY"] and not desk.trades("open")
    step(desk, DAYS[1])
    return desk.trades("open")[0]


def test_buys_the_next_day_ask_not_the_decision_price(desk):
    trade = opened(desk)
    assert (trade["entry_date"], trade["entry_ask"], trade["contracts"]) == (DAYS[1], 3.0, 3)
    assert desk.equity() == pytest.approx(100_000 + ((2.90 - 3.00) * 100 - 1.30) * 3)


def test_sells_at_the_bid_after_two_weeks(desk):
    opened(desk)
    desk.quotes.rows[("SPY", DAYS[2])] = [row(9, 9.1)]
    step(desk, DAYS[2])
    assert desk.trades("open")[0]["last_bid"] == 9
    desk.quotes.rows[("SPY", DAYS[3])] = [row(3.5, 3.6)]
    step(desk, DAYS[3])
    closed = desk.trades("closed")[0]
    assert (closed["exit_bid"], closed["reason"]) == (3.5, "two_weeks")
    assert closed["pnl"] == pytest.approx((50 - 1.30) * 3)


def test_missing_strike_is_estimated_low_and_labelled(desk):
    opened(desk)
    desk.quotes.rows[("SPY", DAYS[3])] = [row(4, 4.1, 98.0), row(1, 1.1, 102.0)]
    step(desk, DAYS[3])
    closed = desk.trades("closed")[0]
    assert closed["exit_bid"] == pytest.approx(2.0) and closed["reason"] == "two_weeks_estimated"


def test_unquoted_position_settles_on_its_expiry_close(desk):
    opened(desk)
    step(desk, DAYS[3])
    assert desk.trades("open")
    desk.quotes.price[("SPY", "2026-06-29")] = 104.0
    step(desk, "2026-07-01")
    assert (desk.trades("closed")[0]["exit_bid"], desk.trades("closed")[0]["reason"]) == (4.0, "expiry")


def test_failed_read_changes_nothing_and_repeats_only_what_failed(desk):
    desk.quotes.rows = {("SPY", DAYS[0]): [row(2.40, 2.45)]}
    desk.quotes.missing = {("TSLA", DAYS[0])}
    with pytest.raises(d.DailyOptionsError):
        step(desk, DAYS[0])
    assert not desk.trades("pending") and "last_day" not in desk._state()
    desk.quotes.missing, desk.quotes.calls = set(), 0
    step(desk, DAYS[0])
    assert desk.quotes.calls == 1 and desk.trades("pending")
    assert step(desk, DAYS[0]) == []


def test_holidays_and_weekends_are_ignored(desk):
    assert step(desk, "2026-12-25") == [] and step(desk, "2026-06-06") == []
    assert desk.quotes.calls == 0


def test_split_voids_the_trade_and_trend_adjusts_for_it(desk):
    opened(desk)
    desk.quotes.split = [("SPY", DAYS[2], 10.0)]
    step(desk, DAYS[2])
    assert (desk.trades("closed")[0]["reason"], desk.trades("closed")[0]["pnl"]) == ("split", 0.0)
    past, closes = ["2026-01-02"], {("X", "2026-01-02"): 1000.0, ("X", "2026-06-01"): 110.0}
    assert d.trend("X", "2026-06-01", past, closes, []) == "put"
    assert d.trend("X", "2026-06-01", past, closes, [("X", "2026-03-02", 10.0)]) == "call"


def test_wide_market_cancels_and_stopping_keeps_managing(desk):
    desk.quotes.rows = {("SPY", DAYS[0]): [row(2.40, 2.45)], ("SPY", DAYS[1]): [row(2.0, 3.0)]}
    step(desk, DAYS[0])
    step(desk, DAYS[1])
    assert desk.trades("cancelled") and not desk.trades("open")


def test_off_switch_still_closes_open_trades(desk):
    opened(desk)
    desk.set_running(OWNER, False)
    desk.quotes.rows[("SPY", DAYS[3])] = [row(1.0, 1.02)]
    step(desk, DAYS[3])
    assert desk.trades("closed") and not desk.trades("pending", "open")


def test_drawdown_halts_entries_until_the_owner_restarts(desk, monkeypatch):
    opened(desk)
    monkeypatch.setattr(d, "LIMITS", d.DeskLimits(max_open_risk=0.05, max_drawdown=0.005))
    desk.quotes.rows[("SPY", DAYS[2])] = [row(0.5, 0.52)]
    assert any("توقف" in note for note in step(desk, DAYS[2]))
    desk.quotes.rows[("SPY", DAYS[3])] = [row(0.4, 0.42)]
    step(desk, DAYS[3])
    assert desk.trades("closed")[0]["reason"] == "drawdown_halt" and not desk.trades("pending")
    desk.set_running(OWNER, True)
    assert not desk.status()["halted"]


def test_controls_are_owner_only_and_status_reads_plainly(desk):
    with pytest.raises(d.DailyOptionsError):
        desk.set_running(222, True)
    opened(desk)
    text = d.status_text(desk.status())
    assert "SPY CALL 100" in text and "لم تثبت ربحيتها" in text
    assert "/dailyon" in commands.OPTIONS_HELP


def test_client_refuses_partial_answers_and_drops_bad_quotes():
    def client(payload):
        return d.DoltQuotes(httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))), attempts=1)

    with pytest.raises(d.DailyOptionsError):
        asyncio.run(client({"query_execution_status": "RowLimit", "rows": [{}]}).chain("SPY", DAYS[0]))
    rows = [{"expiration": "2026-06-29", "strike": "100", "call_put": "Call", "bid": b, "ask": a, "delta": "0.4", "vol": "0.2"}
            for b, a in (("2.0", "2.1"), ("2.2", "2.1"), ("0", "0"), (None, "1"))]
    assert len(asyncio.run(client({"query_execution_status": "Success", "rows": rows}).chain("SPY", DAYS[0]))) == 1


def test_check_reports_whether_it_looked(desk, monkeypatch):
    assert asyncio.run(desk.once()) is None
    desk.bridge.last_poll_ok = d.time.time()
    desk.quotes.day = DAYS[0]
    desk.quotes.rows = {("SPY", DAYS[0]): [row(2.40, 2.45)], ("SPY", DAYS[1]): [row(2.90, 3.00)]}
    assert asyncio.run(desk.once()) == [] and not desk.sent
    desk.quotes.day = DAYS[1]
    assert asyncio.run(desk.once()) and desk.sent[0][0] == OWNER and "شراء تجريبي SPY" in desk.sent[0][1]
