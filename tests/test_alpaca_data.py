"""Alpaca quotes against sample responses. No key and no network is used."""
import asyncio
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from telegram_bridge import options_paper as op
from telegram_bridge.alpaca_data import AlpacaData, AlpacaDataError
from telegram_bridge.railway_bootstrap import ensure_config_from_env
from test_options_engine import OWNER, NY, Desk

NOW = datetime(2026, 12, 28, 11, 0, tzinfo=NY)


def occ(strike, kind="C", day="261228", root="SPY"):
    return f"{root}{day}{kind}{int(strike * 1000):08d}"


def snap(bid, ask, delta=0.35, when=NOW, iv=0.2):
    return {"latestQuote": {"bp": bid, "ap": ask, "t": when.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")},
            "greeks": {"delta": delta}, "impliedVolatility": iv}


def data(handler, feed="indicative"):
    return AlpacaData("KEYID", "SECRETVALUE", feed, httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def test_chain_pages_and_drops_unusable_quotes():
    seen = []

    def handler(request):
        seen.append(request)
        if "page_token" not in request.url.params:
            return httpx.Response(200, json={"next_page_token": "n", "snapshots": {
                occ(601): snap(1.0, 1.1), occ(602): snap(1.2, 1.1), occ(603): snap(1, 1.1, when=NOW - timedelta(hours=1)),
                occ(604, day="261229"): snap(1, 1.1), occ(605, "P"): snap(1, 1.1), occ(606, root="SPYX"): snap(1, 1.1),
                "junk": {}, occ(607): {"latestQuote": None}}})
        return httpx.Response(200, json={"next_page_token": None, "snapshots": {occ(600): snap(1.5, 1.6, delta=None)}})

    rows = asyncio.run(data(handler).chain("SPY", "call", "2026-12-28", 590, 610, NOW))
    assert [(row.strike, row.delta) for row in rows] == [(600.0, None), (601.0, 0.35)]
    assert all(request.method == "GET" and request.url.host == "data.alpaca.markets" for request in seen)
    assert seen[0].headers["APCA-API-KEY-ID"] == "KEYID" and "SECRET" not in str(seen[0].url)


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_errors_never_repeat_the_body_or_keys(status):
    with pytest.raises(AlpacaDataError) as caught:
        asyncio.run(data(lambda _: httpx.Response(status, text="SECRETVALUE leaked")).chain("SPY", "call", "2026-12-28", 1, 2, NOW))
    assert "SECRET" not in str(caught.value)


@pytest.fixture
def quoted(tmp_path, monkeypatch):
    desk = Desk(tmp_path, monkeypatch)
    desk.book = {600: (2.0, 2.1, 0.52), 602: (1.0, 1.05, 0.36), 604: (0.4, 0.45, 0.2)}

    def handler(request):
        low, high = (float(request.url.params[name]) for name in ("strike_price_gte", "strike_price_lte"))
        day = request.url.params["expiration_date"].replace("-", "")[2:]
        kind = request.url.params["type"][0].upper()
        root = request.url.params["root_symbol"]
        return httpx.Response(200, json={"snapshots": {
            occ(k, kind, day, root): snap(b, a, d, desk.now) for k, (b, a, d) in desk.book.items() if low <= k <= high}})

    desk.option_quotes = data(handler)
    desk.engine = op.OptionsPaperEngine(desk.bridge, feed=desk)
    return desk


def test_entry_and_exit_use_the_quoted_ask_and_bid(quoted):
    position = quoted.cycle()["position"]
    assert (position["strike"], position["entry_premium"], position["last_premium"]) == (602.0, 1.05, 1.0)
    quoted.book[602] = (0.7, 0.75, 0.3)
    closed = quoted.cycle(5)["position"]
    assert (closed["exit_reason"], closed["exit_premium"]) == ("stop", 0.7)


def test_missing_quote_waits_instead_of_inventing_a_price(quoted):
    quoted.cycle()
    book, quoted.book = quoted.book, {}
    quoted.spot *= 0.97
    assert quoted.cycle(5)["action"] == "awaiting_quote"
    assert "no fresh quote" in quoted.engine.last_error
    assert quoted.engine.positions()[0]["last_premium"] == 1.0
    quoted.book = {**book, 602: (0.2, 0.25, 0.1)}
    assert quoted.cycle(5)["position"]["exit_premium"] == 0.2


def test_no_quotes_means_no_trade(quoted):
    quoted.book = {}
    assert quoted.cycle()["reason"] == "no fresh option quote for this expiry"
    quoted.book = {602: (0.5, 1.0, 0.35)}
    assert quoted.cycle(5)["reason"] == "spread is too wide for this premium"


def test_older_modelled_positions_stay_modelled(tmp_path, monkeypatch, quoted):
    quoted.option_quotes, keep = None, quoted.option_quotes
    quoted.engine = op.OptionsPaperEngine(quoted.bridge, feed=quoted)
    quoted.cycle()
    quoted.option_quotes = keep
    quoted.engine = op.OptionsPaperEngine(quoted.bridge, feed=quoted)
    quoted.book = {}
    assert quoted.cycle(5)["action"] in {"holding", "closed"}


def test_owner_confirmation_uses_the_previewed_bid_and_expires(quoted):
    quote = asyncio.run(quoted.engine.quote_paper_contract("SPY", "call"))
    assert (quote["premium"], quote["quote_source"]) == (1.05, "alpaca:indicative")
    quoted.now += timedelta(minutes=16)
    with pytest.raises(op.OptionsPaperError, match="انتهت"):
        quoted.engine.commit_paper_trade(OWNER, {**quote, "id": "abcdabcdabcd"})
    quote = asyncio.run(quoted.engine.quote_paper_contract("SPY", "call"))
    assert quoted.engine.commit_paper_trade(OWNER, {**quote, "id": "abcdabcdabcd"})["last_premium"] == 1.0


def test_spy_price_comes_from_alpaca_and_falls_back(monkeypatch):
    monkeypatch.setattr(op.time, "time", lambda: NOW.timestamp())
    old = {"symbol": "SPY", "spot": 1.0, "closes_5m": [1.0], "timestamp": 1, "market_open": False}

    async def keyless(self, symbol):
        return dict(old)

    monkeypatch.setattr(op.KeylessUnderlyingFeed, "snapshot", keyless)
    opened = NOW.replace(hour=9, minute=30)

    def bars(count):
        return lambda _: httpx.Response(200, json={"bars": [
            {"t": (opened + timedelta(minutes=5 * i)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "c": 600 + i} for i in range(count)]})

    async def read(handler, symbol="SPY"):
        return await op.AlpacaFeed(data(handler)).snapshot(symbol)

    live = asyncio.run(read(bars(17)))
    assert (live["spot"], live["market_open"], live["price_source"]) == (616, True, "Alpaca IEX")
    assert asyncio.run(read(bars(5))) == old
    assert asyncio.run(read(lambda _: httpx.Response(500))) == old
    assert asyncio.run(read(bars(17), "SPX")) == old


def test_keys_come_from_the_environment_and_never_enable_trading(tmp_path, monkeypatch):
    env = {"TELEGRAM_BOT_TOKEN": "12345678:" + "A" * 35, "TELEGRAM_OWNER_CHAT_ID": "111"}
    monkeypatch.delenv("ALPACA_OPTIONS_FEED", raising=False)
    made = ensure_config_from_env(tmp_path / "c.json", {**env, "ALPACA_API_KEY_ID": "K", "ALPACA_API_SECRET_KEY": "S"})
    assert isinstance(op.feed_from_config(made), op.AlpacaFeed)
    assert made.trading_enabled is False and "S'" not in repr(made)
    assert not isinstance(op.feed_from_config(ensure_config_from_env(tmp_path / "d.json", env)), op.AlpacaFeed)
    for bad in ({"ALPACA_API_KEY_ID": "K"}, {"ALPACA_OPTIONS_FEED": "x"}):
        with pytest.raises(ValueError):
            ensure_config_from_env(tmp_path / "e.json", {**env, **bad})
