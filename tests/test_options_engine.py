"""Live paper engine under a controlled clock."""
import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from telegram_bridge import options_paper as op
from telegram_bridge.storage import Store

OWNER = 111
NY = op.NY


class Desk:
    def __init__(self, tmp_path, monkeypatch, start=datetime(2026, 12, 28, 11, 0, tzinfo=NY)):
        self.now = start
        monkeypatch.setattr(op.time, "time", lambda: self.now.timestamp())
        self.spot, self.trend, self.vix, self.daily, self.fail = 600.0, 1, 18.0, {}, set()
        self.messages = []
        store = Store(tmp_path / "desk.sqlite3")
        store.owns_lease = lambda owner: True

        async def send(chat_id, text, request_id, **_):
            self.messages.append((chat_id, text))

        self.bridge = SimpleNamespace(
            config=SimpleNamespace(allowed_chat_ids=(OWNER,)), store=store, owner="t", poll_error=None,
            stop=asyncio.Event(), send=send)
        self.engine = op.OptionsPaperEngine(self.bridge, feed=self)
        self.engine.set_running(OWNER, True)

    async def snapshot(self, symbol):
        if symbol in self.fail:
            raise op.OptionsPaperError("feed down")
        scale = 10.0 if symbol == "SPX" else 1.0
        closes = [self.spot * scale * (1 + self.trend * 0.0015 * (i - 29)) for i in range(30)]
        return {"symbol": symbol, "spot": closes[-1], "closes_5m": closes, "vix": self.vix, "headlines": [],
                "daily_closes": [600 * scale * (1 + 0.004 * (-1) ** i) for i in range(40)],
                "timestamp": self.now.timestamp(), "market_open": op.is_regular_session(self.now),
                "daily_by_date": {day: value * scale for day, value in self.daily.items()}}

    def cycle(self, minutes=0, symbols=("SPY",)):
        self.now += timedelta(minutes=minutes)
        self.bridge.last_poll_ok = self.now.timestamp()
        return asyncio.run(self.engine.once(symbols=symbols, force_new_slot=True))


@pytest.fixture
def desk(tmp_path, monkeypatch):
    return Desk(tmp_path, monkeypatch)


def test_entry_pays_the_ask_and_risks_one_percent(desk):
    position = desk.cycle()["position"]
    assert position["option_type"] == "call"
    assert position["last_premium"] < position["entry_premium"]
    assert position["contracts"] * position["entry_premium"] * 100 <= 1000
    # Costs show up at once instead of appearing as a free fill.
    assert desk.engine.pnl()["paper_equity"] < 100_000


def test_flat_round_trip_loses_the_spread_and_fees(desk):
    position = desk.cycle()["position"]
    desk.trend = -1
    closed = desk.cycle(1)["position"]
    assert closed["exit_reason"] == "signal_reversal"
    expected = ((closed["exit_premium"] - position["entry_premium"]) * 100 - 1.30) * position["contracts"]
    assert closed["pnl"] == pytest.approx(expected)
    assert closed["pnl"] < 0


def test_contract_expiring_today_is_flat_before_the_close(desk):
    desk.now, desk.vix = desk.now.replace(hour=13, minute=0), 26.0
    position = desk.cycle()["position"]
    assert position["expiry"] == "2026-12-28"
    result = None
    for _ in range(40):
        result = desk.cycle(5)
        if result["action"] == "closed":
            break
    assert result["action"] == "closed"
    assert desk.now < datetime(2026, 12, 28, 16, 0, tzinfo=NY)


def test_missed_expiry_settles_on_its_own_close_not_the_next_open(desk):
    desk.now, desk.vix = desk.now.replace(hour=13, minute=0), 26.0
    position = desk.cycle()["position"]
    # Outage until the next morning, when the market has gapped far higher.
    desk.daily = {"2026-12-28": position["strike"] + 1.5, "2026-12-29": position["strike"] + 40}
    desk.spot = position["strike"] + 40
    desk.now = datetime(2026, 12, 29, 9, 45, tzinfo=NY)
    closed = desk.cycle()["position"]
    assert closed["exit_reason"] == "expiry"
    assert closed["exit_premium"] == pytest.approx(1.5)


def test_expiry_settles_the_same_evening(desk):
    desk.now, desk.vix = desk.now.replace(hour=13, minute=0), 26.0
    position = desk.cycle()["position"]
    desk.daily = {"2026-12-28": position["strike"] - 3}
    desk.now = datetime(2026, 12, 28, 16, 5, tzinfo=NY)
    closed = desk.cycle()["position"]
    assert (closed["exit_reason"], closed["exit_premium"]) == ("expiry", 0)


def test_unknown_settlement_price_is_reported_not_invented(desk):
    desk.now, desk.vix = desk.now.replace(hour=13, minute=0), 26.0
    desk.cycle()
    desk.now = datetime(2026, 12, 28, 16, 5, tzinfo=NY)
    assert desk.cycle()["action"] == "awaiting_settlement"
    assert "closing price is unavailable" in desk.engine.last_error
    assert len(desk.engine.positions()) == 1


def test_stopping_blocks_entries_but_still_manages_exits(desk):
    desk.cycle()
    desk.engine.set_running(OWNER, False)
    desk.spot *= 0.97
    assert desk.cycle(5)["position"]["exit_reason"] == "stop"
    assert desk.cycle(60) == {"action": "stopped"}


def test_cooldown_then_loss_streak_ends_the_day(desk):
    reasons = []
    for _ in range(3):
        desk.spot = 600.0
        assert desk.cycle(31)["action"] == "opened"
        desk.spot = 582.0
        assert desk.cycle(5)["position"]["exit_reason"] == "stop"
        reasons.append(desk.cycle(5).get("reason"))
    assert reasons[0] == "cooling down after the last exit"
    assert reasons[2] == "consecutive loss limit reached for today"


def test_spx_does_not_double_the_spy_bet(desk, monkeypatch):
    # Room for an SPX contract, so only the correlation rule can stop it.
    monkeypatch.setattr(op, "LIMITS", op.DeskLimits(risk_per_trade=0.10, max_open_risk=0.30, max_drawdown=0.5))
    result = desk.cycle(symbols=("SPY", "SPX"))
    assert [row["action"] for row in result["results"]] == ["opened", "hold"]
    assert result["results"][1]["reason"] == "same-direction exposure is already open"


def test_one_broken_feed_does_not_stop_the_other_symbol(desk):
    desk.cycle()
    desk.spot *= 0.97
    desk.fail = {"SPX"}
    result = desk.cycle(5, symbols=("SPX", "SPY"))
    assert [row["action"] for row in result["results"]] == ["error", "closed"]
    assert desk.engine.last_error == "SPX: feed down"


def test_drawdown_halt_closes_blocks_notifies_and_needs_the_owner(desk, monkeypatch):
    monkeypatch.setattr(op, "LIMITS", op.DeskLimits(max_drawdown=0.0005, stop_loss=0.99, daily_loss=0.9))
    desk.cycle()
    desk.spot *= 0.998
    desk.cycle(5)
    assert desk.engine.risk_status()["halted"]
    assert any("توقف" in text and chat == OWNER for chat, text in desk.messages)
    assert desk.cycle(5)["position"]["exit_reason"] == "drawdown_halt"
    desk.now = datetime(2026, 12, 29, 11, 0, tzinfo=NY)
    assert "drawdown halt" in desk.cycle()["reason"]
    desk.engine.set_running(OWNER, True)
    assert desk.cycle(5)["action"] == "opened"


def test_owner_confirmation_is_checked_again(desk):
    quote = asyncio.run(desk.engine.quote_paper_contract("SPY", "call"))
    assert quote["can_open"]
    with pytest.raises(op.OptionsPaperError, match="إدارة المخاطر"):
        desk.engine.commit_paper_trade(OWNER, {**quote, "id": "abcdabcdabcd", "contracts": 10, "premium": 9.0})
    opened = desk.engine.commit_paper_trade(OWNER, {**quote, "id": "abcdabcdabcd"})
    assert opened["last_premium"] < opened["entry_premium"] == quote["premium"]


def test_implied_volatility_prefers_vix_and_marks_up_the_fallback():
    daily = [100 * (1 + 0.005 * (-1) ** i) for i in range(40)]
    assert op._implied_volatility({"vix": 22.0, "daily_closes": daily}) == 0.22
    for missing in (None, float("nan"), 0, True):
        assert op._implied_volatility({"vix": missing, "daily_closes": daily}) == pytest.approx(op._volatility(daily) * 1.15)


def test_wide_spread_on_a_cheap_late_contract_is_refused(desk):
    desk.now, desk.vix = desk.now.replace(hour=13, minute=55), 8.0
    assert desk.cycle()["reason"] == "spread is too wide for this premium"


def test_option_clock_counts_market_time_not_calendar_time():
    def left(expiry, *when):
        return op._time_to_expiry(expiry, datetime(*when, tzinfo=NY)) * 252

    assert left("2026-12-28", 2026, 12, 28, 9, 30) == pytest.approx(0.75)
    assert left("2026-12-28", 2026, 12, 28, 12, 45) == pytest.approx(0.375)
    assert left("2026-12-29", 2026, 12, 28, 16, 0) == pytest.approx(1.0)
    # A weekend adds no market time.
    assert left("2026-12-28", 2026, 12, 24, 13, 0) == pytest.approx(1.0)
    # VIX 18 means about a 1.1% day, so an at-the-money same-day call at the open is near 0.4 * 600 * 1%.
    price = op.theoretical_option("SPX", "call", 6000, 6000, op._time_to_expiry("2026-12-28", datetime(2026, 12, 28, 9, 30, tzinfo=NY)), 0.18)
    assert 21 < price["premium"] < 26
