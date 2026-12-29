"""Maintained replacement for ``telegram_bridge/options_paper.py``.

The rest of ``telegram_bridge`` ships inside the checksummed source archive.
The Dockerfile, the session workflow, and the tests copy this file over the
archived one, so edit it here. Paper only: no orders. With Alpaca data keys the
desk trades on quoted bids and asks; without them premiums are modelled.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import statistics
import sqlite3
import time
import uuid
from datetime import date, datetime
from urllib.parse import quote

import httpx

from options_desk.manager import (
    DeskLimits, DeskState, drawdown_breached, entry_block, exit_reason, size_contracts,
)
from options_desk.pricing import ExecutionModel, black_scholes

from .alpaca_data import AlpacaData, AlpacaDataError
from .daily_options import DailyOptionsDesk
from .nyse import NY, is_regular_session, next_session, session_close_at

SYMBOLS = ("SPY", "SPX")
INTERVAL_SECONDS = 300
STARTING_CASH = 100000.0
MULTIPLIER = 100
LIMITS = DeskLimits()
EXECUTION = ExecutionModel()
# Options usually trade above realised volatility. Used only when VIX is missing.
REALISED_TO_IMPLIED = 1.15
# Share of close-to-close variance that falls inside the session. An assumption.
SESSION_VARIANCE_SHARE = 0.75
_EXPIRY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def re_proposal_id(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{12}", value))


class OptionsPaperError(ValueError):
    pass


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs(kind: str, spot: float, strike: float, t: float, vol: float, r: float = 0.04, q: float = 0.013):
    t = max(t, 1 / (365 * 24 * 12))
    vol = max(vol, 0.01)
    root = math.sqrt(t)
    d1 = (math.log(spot / strike) + (r - q + 0.5 * vol * vol) * t) / (vol * root)
    d2 = d1 - vol * root
    if kind == "call":
        premium = spot * math.exp(-q * t) * _cdf(d1) - strike * math.exp(-r * t) * _cdf(d2)
        delta = math.exp(-q * t) * _cdf(d1)
    else:
        premium = strike * math.exp(-r * t) * _cdf(-d2) - spot * math.exp(-q * t) * _cdf(-d1)
        delta = -math.exp(-q * t) * _cdf(-d1)
    return max(premium, 0.01), delta


def _american(kind: str, spot: float, strike: float, t: float, vol: float, r: float = 0.04, q: float = 0.013):
    t = max(t, 1 / (365 * 24 * 12))
    steps = 80
    dt = t / steps
    u = math.exp(vol * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp((r - q) * dt)
    p = min(max((growth - d) / (u - d), 0.0), 1.0)
    disc = math.exp(-r * dt)
    values = []
    for j in range(steps + 1):
        s = spot * (u ** j) * (d ** (steps - j))
        values.append(max(s - strike, 0.0) if kind == "call" else max(strike - s, 0.0))
    for step in range(steps - 1, -1, -1):
        nxt = []
        for j in range(step + 1):
            s = spot * (u ** j) * (d ** (step - j))
            hold = disc * (p * values[j + 1] + (1 - p) * values[j])
            exercise = max(s - strike, 0.0) if kind == "call" else max(strike - s, 0.0)
            nxt.append(max(hold, exercise))
        values = nxt
    return max(values[0], 0.01)


def theoretical_option(symbol: str, kind: str, spot: float, strike: float, t: float, vol: float) -> dict:
    if symbol not in SYMBOLS or kind not in {"call", "put"} or min(spot, strike, t, vol) <= 0:
        raise OptionsPaperError("Invalid theoretical option inputs.")
    if symbol == "SPX":
        premium, delta = _bs(kind, spot, strike, t, vol)
        return {"premium": premium, "delta": delta, "style": "european", "settlement": "cash"}
    premium = _american(kind, spot, strike, t, vol)
    bump = max(spot * 0.001, 0.05)
    up = _american(kind, spot + bump, strike, t, vol)
    down = _american(kind, max(spot - bump, 0.01), strike, t, vol)
    delta = (up - down) / (2 * bump)
    return {"premium": premium, "delta": max(-1.0, min(1.0, delta)), "style": "american", "settlement": "shares"}


def _extract_headlines(payload: dict) -> list[str]:
    items = payload.get("news", []) if isinstance(payload, dict) else []
    seen: set[str] = set()
    headlines: list[str] = []
    for item in items if isinstance(items, list) else []:
        title = str(item.get("title", "")).strip() if isinstance(item, dict) else ""
        if title and title not in seen:
            seen.add(title)
            headlines.append(title)
        if len(headlines) >= 8:
            break
    return headlines


class KeylessUnderlyingFeed:
    """Underlying-price feed only. It never fetches or represents a real option chain."""
    def __init__(self, client: httpx.AsyncClient | None = None):
        self.client = client or httpx.AsyncClient(timeout=12, follow_redirects=False, trust_env=False,
                                                 headers={"User-Agent": "FahadPaperOptions/5"})

    async def _chart(self, symbol: str, interval: str, range_: str):
        ticker = {"SPX": "^SPX", "VIX": "^VIX"}.get(symbol, "SPY")
        url = "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(ticker, safe="")
        response = await self.client.get(url, params={"interval": interval, "range": range_})
        response.raise_for_status()
        data = response.json()
        result = data.get("chart", {}).get("result")
        if not isinstance(result, list) or not result:
            raise OptionsPaperError("Underlying feed returned no chart data.")
        return result[0]

    @staticmethod
    def _closes(chart: dict) -> list[float]:
        values = ((chart.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
        return [float(v) for v in values if isinstance(v, (int, float)) and v > 0 and math.isfinite(v)]

    @staticmethod
    def _closes_by_date(chart: dict) -> dict[str, float]:
        """Daily closes keyed by New York date, for settling expired contracts."""
        values = ((chart.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
        return {datetime.fromtimestamp(int(ts), NY).date().isoformat(): float(v)
                for ts, v in zip(chart.get("timestamp") or [], values)
                if isinstance(v, (int, float)) and v > 0 and math.isfinite(v)}

    async def _vix(self) -> float | None:
        try:
            closes = self._closes(await self._chart("VIX", "5m", "1d"))
        except Exception:
            return None
        return closes[-1] if closes else None

    async def _headlines(self, symbol: str) -> list[str]:
        query = "SPY ETF" if symbol == "SPY" else "S&P 500 index"
        try:
            response = await self.client.get("https://query1.finance.yahoo.com/v1/finance/search",
                                             params={"q": query, "newsCount": 8, "quotesCount": 0})
            response.raise_for_status()
            return _extract_headlines(response.json())
        except Exception:
            return []

    async def snapshot(self, symbol: str) -> dict:
        if symbol not in SYMBOLS:
            raise OptionsPaperError("Only SPY and SPX are supported.")
        intraday, daily, headlines, vix = await asyncio.gather(
            self._chart(symbol, "5m", "1d"), self._chart(symbol, "1d", "3mo"), self._headlines(symbol), self._vix())
        closes = self._closes(intraday)
        daily_closes = self._closes(daily)
        timestamps = intraday.get("timestamp") or []
        if len(closes) < 14 or len(daily_closes) < 20 or not timestamps:
            raise OptionsPaperError("Underlying feed has insufficient bars.")
        ts = int(timestamps[-1])
        now = time.time()
        et = datetime.fromtimestamp(now, NY)
        market_open = is_regular_session(et)
        if now - ts > 20 * 60:
            market_open = False
        return {"symbol": symbol, "spot": closes[-1], "closes_5m": closes, "daily_closes": daily_closes,
                "timestamp": ts, "market_open": market_open, "headlines": headlines,
                "vix": vix, "daily_by_date": self._closes_by_date(daily)}

    async def close(self):
        await self.client.aclose()


class AlpacaFeed(KeylessUnderlyingFeed):
    """SPY's intraday price and all option quotes from Alpaca; daily history as before.

    SPX has no index feed on Alpaca's stock API, so its level stays with the
    keyless source.
    """
    def __init__(self, quotes: AlpacaData, client: httpx.AsyncClient | None = None):
        super().__init__(client)
        self.option_quotes = quotes

    async def snapshot(self, symbol: str) -> dict:
        snapshot = await super().snapshot(symbol)
        if symbol != "SPY":
            return snapshot
        now = datetime.fromtimestamp(time.time(), NY)
        close_at = session_close_at(now.date())
        if close_at is None:
            return snapshot
        opened = now.replace(hour=9, minute=30, second=0, microsecond=0)
        try:
            bars = [bar for bar in await self.option_quotes.bars(symbol, opened) if bar[0] < close_at.timestamp()]
        except AlpacaDataError:
            return snapshot
        if len(bars) < 14:
            return snapshot
        fresh = now.timestamp() - bars[-1][0] <= 20 * 60
        return {**snapshot, "spot": bars[-1][1], "closes_5m": [close for _, close in bars], "timestamp": bars[-1][0],
                "market_open": is_regular_session(now) and fresh, "price_source": "Alpaca IEX"}

    async def close(self):
        await self.option_quotes.close()
        await super().close()


def feed_from_config(config):
    """Alpaca when its keys are set. Half a pair is an error, not a silent fallback."""
    key, secret = getattr(config, "alpaca_key_id", ""), getattr(config, "alpaca_secret_key", "")
    if not key and not secret:
        return KeylessUnderlyingFeed()
    return AlpacaFeed(AlpacaData(key, secret, os.environ.get("ALPACA_OPTIONS_FEED", "").strip().lower() or "indicative"))


def _ema(values: list[float], span: int) -> float:
    alpha = 2.0 / (span + 1)
    value = values[0]
    for x in values[1:]:
        value = alpha * x + (1 - alpha) * value
    return value


def _signal(closes: list[float]) -> tuple[str, float, str]:
    if len(closes) < 14:
        return "hold", 0.0, "insufficient intraday bars"
    fast, slow = _ema(closes[-14:], 5), _ema(closes[-20:] if len(closes) >= 20 else closes, 13)
    ret = closes[-1] / closes[-7] - 1 if len(closes) >= 7 else 0.0
    gap = fast / slow - 1
    strength = min(1.0, abs(ret) * 80 + abs(gap) * 150)
    if fast > slow and ret > 0.001:
        return "call", strength, "upward EMA and 30-minute momentum agree"
    if fast < slow and ret < -0.001:
        return "put", strength, "downward EMA and 30-minute momentum agree"
    return "hold", strength, "momentum is mixed or weak"


def _volatility(daily: list[float]) -> float:
    returns = [math.log(b / a) for a, b in zip(daily, daily[1:]) if a > 0 and b > 0]
    if len(returns) < 10:
        return 0.25
    return min(1.20, max(0.12, statistics.stdev(returns) * math.sqrt(252)))


def _implied_volatility(snapshot: dict) -> float:
    """VIX when the feed has it, otherwise realised volatility with a markup."""
    vix = snapshot.get("vix")
    if isinstance(vix, (int, float)) and not isinstance(vix, bool) and math.isfinite(vix) and 5 <= vix <= 150:
        return float(vix) / 100
    return min(1.20, _volatility(snapshot["daily_closes"]) * REALISED_TO_IMPLIED)


def _minutes(later: datetime, earlier: datetime) -> float:
    return (later - earlier).total_seconds() / 60


def _next_weekday(day):
    """Compatibility alias. The next session is the next NYSE session, not the next weekday."""
    return next_session(day)


def _expiry(strength: float, now: datetime) -> str:
    local = now.astimezone(NY)
    close_at = session_close_at(local.date())
    cutoff = local.replace(hour=14, minute=0, second=0, microsecond=0)
    if close_at is not None and local < close_at and local < cutoff and strength >= 0.75:
        return local.date().isoformat()
    return next_session(local.date()).isoformat()


def _session_close_or_regular(expiry: str) -> datetime:
    day = date.fromisoformat(expiry)
    return session_close_at(day) or datetime.fromisoformat(expiry + "T16:00:00").replace(tzinfo=NY)


def _time_to_expiry(expiry: str, now: datetime) -> float:
    """Years of *market* time left, on a 252-session clock.

    Volatility indices annualize over trading days, and most of a day's
    movement happens while the market is open. Counting calendar hours instead
    prices a same-day option at well under half its value, which made buying
    and holding one intraday look profitable even on random prices.
    """
    local = now.astimezone(NY)
    last = date.fromisoformat(expiry)
    left = 0.0
    close_at = session_close_at(local.date())
    if close_at is not None and local < close_at:
        open_at = local.replace(hour=9, minute=30, second=0, microsecond=0)
        remaining = (close_at - max(local, open_at)).total_seconds() / (close_at - open_at).total_seconds()
        left = SESSION_VARIANCE_SHARE * remaining + (1 - SESSION_VARIANCE_SHARE if local < open_at else 0.0)
    day = next_session(local.date())
    while day <= last:
        left += 1.0
        day = next_session(day)
    return max(left, SESSION_VARIANCE_SHARE / 78) / 252  # never below five minutes of trading


def _select_contract(symbol: str, kind: str, spot: float, expiry: str, iv: float, now: datetime) -> dict:
    step = 1.0 if symbol == "SPY" else 5.0
    center = round(spot / step) * step
    t = _time_to_expiry(expiry, now)
    candidates = []
    for offset in range(-10, 11):
        strike = max(step, center + offset * step)
        priced = theoretical_option(symbol, kind, spot, strike, t, iv)
        candidates.append({**priced, "strike": strike, "expiry": expiry, "iv": iv})
    return min(candidates, key=lambda x: abs(abs(x["delta"]) - 0.35))


class OptionsPaperEngine:
    def __init__(self, bridge, feed=None, model_ensemble=None):
        self.bridge, self.config, self.store = bridge, bridge.config, bridge.store
        self.feed = feed or feed_from_config(self.config)
        # None means modelled premiums. A position keeps the source it was opened on.
        self.quotes = getattr(self.feed, "option_quotes", None)
        # Independent once-a-day desk with its own source, positions, and switch.
        self.daily = DailyOptionsDesk(bridge)
        self._previews: dict[tuple, tuple[float, float]] = {}
        self.model_ensemble = model_ensemble
        self.lock = asyncio.Lock()
        self.last_error = None
        self._force_counter = 0
        with self.store.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS option_position_peaks (
                position_id TEXT PRIMARY KEY, best_bid REAL NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS option_position_sources (
                position_id TEXT PRIMARY KEY, source TEXT NOT NULL)""")

    @property
    def owner_chat_id(self) -> int:
        return self.config.allowed_chat_ids[0]

    def _state(self) -> dict:
        try:
            return json.loads(self.store.get("options_paper_state", "{}"))
        except json.JSONDecodeError:
            return {}

    def running(self) -> bool:
        return self._state().get("running") is True

    def set_running(self, chat_id: int, running: bool) -> dict:
        if chat_id != self.owner_chat_id:
            raise OptionsPaperError("Options paper controls are restricted to the owner chat.")
        state = {**self._state(), "running": bool(running), "changed_at": time.time()}
        if running:
            # Restarting is the owner's explicit reset: measure the next drawdown from here.
            state.update(halted=False, peak_equity=self.pnl()["paper_equity"])
        self.store.set("options_paper_state", json.dumps(state, sort_keys=True))
        return {"running": state["running"], "paper_only": True, "symbols": list(SYMBOLS)}

    def positions(self) -> list[dict]:
        with self.store.lock:
            rows = self.store.db.execute("SELECT * FROM option_positions WHERE status='open' ORDER BY entry_time DESC").fetchall()
        return [dict(r) for r in rows]

    def trades(self, limit: int = 20) -> list[dict]:
        with self.store.lock:
            rows = self.store.db.execute("SELECT * FROM option_positions WHERE status='closed' ORDER BY exit_time DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def pnl(self) -> dict:
        with self.store.lock:
            row = self.store.db.execute("SELECT COALESCE(SUM(pnl),0),COUNT(*) FROM option_positions WHERE status='closed'").fetchone()
            open_rows = self.store.db.execute("SELECT entry_premium,last_premium,contracts,multiplier FROM option_positions WHERE status='open'").fetchall()
        realized = float(row[0])
        unrealized = sum((r["last_premium"] - r["entry_premium"]) * r["contracts"] * r["multiplier"]
                         - EXECUTION.fee_per_contract * r["contracts"] for r in open_rows)
        return {"starting_cash": STARTING_CASH, "realized_pnl": round(realized, 2), "unrealized_pnl": round(unrealized, 2),
                "paper_equity": round(STARTING_CASH + realized + unrealized, 2), "closed_trades": int(row[1]),
                "open_positions": len(open_rows)}

    def risk_status(self) -> dict:
        state, equity = self._state(), self.pnl()["paper_equity"]
        peak = float(state.get("peak_equity") or equity)
        return {"halted": bool(state.get("halted")), "peak_equity": round(peak, 2),
                "drawdown": round(max(0.0, 1 - equity / peak), 4) if peak > 0 else 0.0,
                "day_start_equity": round(self._day_start_equity(), 2),
                "risk_per_trade": LIMITS.risk_per_trade, "daily_loss_limit": LIMITS.daily_loss,
                "drawdown_limit": LIMITS.max_drawdown}

    def source(self) -> str:
        return f"alpaca:{self.quotes.feed}" if self.quotes else "model"

    def _source_of(self, position_id: str) -> str:
        with self.store.lock:
            row = self.store.db.execute("SELECT source FROM option_position_sources WHERE position_id=?", (position_id,)).fetchone()
        return row["source"] if row else "model"

    async def _price_entry(self, symbol: str, kind: str, spot: float, expiry: str, iv: float, now: datetime) -> dict | None:
        """Best contract with the bid and ask to trade on, or None when nothing is quoted."""
        if self.quotes is None:
            contract = _select_contract(symbol, kind, spot, expiry, iv, now)
            return {**contract, "ask": EXECUTION.buy(contract["premium"]), "bid": EXECUTION.sell(contract["premium"])}
        rows = await self.quotes.chain(symbol, kind, expiry, spot * 0.95, spot * 1.05, datetime.fromtimestamp(time.time(), NY))
        years, best = _time_to_expiry(expiry, now), None
        for row in rows:
            if row.bid <= 0:
                continue
            used_iv = row.iv or iv
            delta = row.delta if row.delta is not None else _bs(kind, spot, row.strike, years, used_iv)[1]
            if best is None or abs(abs(delta) - 0.35) < abs(abs(best["delta"]) - 0.35):
                best = {"strike": row.strike, "delta": delta, "iv": used_iv, "ask": row.ask, "bid": row.bid,
                        "style": "european" if symbol == "SPX" else "american",
                        "settlement": "cash" if symbol == "SPX" else "shares"}
        return best

    def status(self) -> dict:
        return {"running": self.running(), "paper_only": True, "symbols": list(SYMBOLS),
                "interval_seconds": INTERVAL_SECONDS, "positions": self.positions(), "pnl": self.pnl(), "risk": self.risk_status(), "quote_source": self.source(),
                "last_error": self.last_error}

    def model_status(self) -> dict:
        if self.model_ensemble is None:
            return {"enabled": bool(getattr(self.config, "options_models_enabled", False)),
                    "available": [], "errors": {},
                    "device": getattr(self.config, "options_model_device", "auto")}
        result = self.model_ensemble.status()
        return {"enabled": True, "device": getattr(self.config, "options_model_device", "auto"), **result}

    def _slot(self, force: bool = False) -> int:
        base = int(time.time() // INTERVAL_SECONDS)
        if force:
            self._force_counter += 1
            return base + self._force_counter + 10_000_000
        return base

    def _record_decision(self, symbol: str, slot: int, action: str, reason: str) -> bool:
        try:
            with self.store.transaction() as db:
                db.execute("INSERT INTO option_decisions VALUES (?,?,?,?,?)", (symbol, slot, action, reason, time.time()))
            return True
        except sqlite3.IntegrityError:
            return False

    def _record_model_signal(self, symbol: str, slot: int, result) -> None:
        components = json.dumps([vote.as_dict() for vote in result.votes], sort_keys=True)
        with self.store.transaction() as db:
            db.execute("""INSERT OR IGNORE INTO option_model_signals
                (symbol,decision_slot,decision,confidence,score,components,degraded,reason,created)
                VALUES (?,?,?,?,?,?,?,?,?)""",
                (symbol, slot, result.kind, float(result.confidence), float(result.score), components,
                 1 if result.degraded else 0, result.reason, time.time()))

    @staticmethod
    def _midnight() -> float:
        return datetime.fromtimestamp(time.time(), NY).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()

    def _day_start_equity(self) -> float:
        """Equity when the desk first looked today, so overnight and open losses count too."""
        today = datetime.fromtimestamp(time.time(), NY).date().isoformat()
        try:
            saved = json.loads(self.store.get("options_day_start", "{}"))
        except json.JSONDecodeError:
            saved = {}
        if saved.get("date") != today:
            saved = {"date": today, "equity": self.pnl()["paper_equity"]}
            self.store.set("options_day_start", json.dumps(saved, sort_keys=True))
        return float(saved["equity"])

    def _desk_state(self, minutes_to_close: float = math.inf) -> DeskState:
        start = self._midnight()
        with self.store.lock:
            opened = self.store.db.execute(
                "SELECT COUNT(*) FROM option_positions WHERE entry_time>=?", (start,)).fetchone()[0]
            closed = self.store.db.execute(
                "SELECT pnl,exit_time FROM option_positions WHERE status='closed' AND exit_time>=? ORDER BY exit_time DESC",
                (start,)).fetchall()
        losses = 0
        for row in closed:
            if row["pnl"] >= 0:
                break
            losses += 1
        state, equity, positions = self._state(), self.pnl()["paper_equity"], self.positions()
        return DeskState(
            equity=equity, day_start_equity=self._day_start_equity(),
            peak_equity=float(state.get("peak_equity") or equity),
            open_risk=sum(max(p["last_premium"], 0) * p["contracts"] * p["multiplier"] for p in positions),
            open_directions=tuple(p["option_type"] for p in positions), trades_today=int(opened),
            consecutive_losses_today=losses,
            minutes_since_exit=(time.time() - closed[0]["exit_time"]) / 60 if closed else None,
            minutes_to_close=minutes_to_close, halted=bool(state.get("halted")))

    @staticmethod
    def _cost_per_contract(ask: float) -> float:
        """Most a long contract can lose: the premium and both fees."""
        return ask * MULTIPLIER + 2 * EXECUTION.fee_per_contract

    async def _check_drawdown(self) -> None:
        state, equity = self._state(), self.pnl()["paper_equity"]
        peak = max(float(state.get("peak_equity") or equity), equity)
        breached = drawdown_breached(LIMITS, equity, peak)
        if peak != state.get("peak_equity") or breached and not state.get("halted"):
            self.store.set("options_paper_state", json.dumps(
                {**state, "peak_equity": peak, "halted": bool(state.get("halted")) or breached}, sort_keys=True))
        if breached and not state.get("halted"):
            await self._notify(
                f"مكتب العقود التجريبي توقف: التراجع بلغ {1 - equity / peak:.1%}. "
                "ستُغلق المراكز المفتوحة ولن يُفتح جديد حتى ترسل /optionson.", f"halt:{state.get('changed_at')}:{peak}")

    def _close_position(self, pos: dict, bid: float, spot: float, reason: str) -> dict:
        """Close at ``bid``. The stored P/L is net of the entry and exit fees."""
        pnl = ((bid - pos["entry_premium"]) * pos["multiplier"] - 2 * EXECUTION.fee_per_contract) * pos["contracts"]
        with self.store.transaction() as db:
            db.execute("""UPDATE option_positions SET status='closed',last_premium=?,last_spot=?,last_mark_time=?,
                exit_premium=?,exit_spot=?,exit_time=?,exit_reason=?,pnl=? WHERE id=? AND status='open'""",
                       (bid, spot, time.time(), bid, spot, time.time(), reason, pnl, pos["id"]))
            db.execute("DELETE FROM option_position_peaks WHERE position_id=?", (pos["id"],))
            db.execute("DELETE FROM option_position_sources WHERE position_id=?", (pos["id"],))
        return {"action": "closed", "position": self.position_by_id(pos["id"])}

    def _open_position(self, symbol: str) -> dict | None:
        with self.store.lock:
            row = self.store.db.execute("SELECT * FROM option_positions WHERE status='open' AND symbol=?", (symbol,)).fetchone()
        return dict(row) if row else None

    def _settle_expired(self, symbol: str, snapshot: dict) -> dict | None:
        """Settle at intrinsic value on the expiry session's own close.

        The market is already shut when a contract expires, so this has to run
        before the market-hours check. A later session's price is never used.
        """
        pos = self._open_position(symbol)
        if pos is None or datetime.fromtimestamp(time.time(), NY) < _session_close_or_regular(pos["expiry"]):
            return None
        spot = (snapshot.get("daily_by_date") or {}).get(pos["expiry"])
        if spot is None:
            self.last_error = f"{symbol} expired {pos['expiry']} but its closing price is unavailable; not settled."
            return {"action": "awaiting_settlement", "position": pos}
        value = black_scholes(pos["option_type"], spot, pos["strike"], 0, 1.0).price
        return self._close_position(pos, value, spot, "expiry")

    async def _mark_or_close(self, symbol: str, snapshot: dict, kind: str, strength: float, now: datetime):
        pos = self._open_position(symbol)
        if pos is None:
            return None
        iv = _implied_volatility(snapshot)
        priced = theoretical_option(symbol, pos["option_type"], float(snapshot["spot"]), float(pos["strike"]),
                                    _time_to_expiry(pos["expiry"], now), iv)
        bid = EXECUTION.sell(priced["premium"])
        if self._source_of(pos["id"]) != "model":
            # Never swap in a modelled price for a quoted position: wait for a quote instead.
            row = await self.quotes.quote(symbol, pos["option_type"], float(pos["strike"]), pos["expiry"],
                                          datetime.fromtimestamp(time.time(), NY)) if self.quotes else None
            if row is None:
                self.last_error = f"{symbol} position has no fresh quote; its exits are waiting."
                return {"action": "awaiting_quote", "position": pos}
            bid, iv = row.bid, row.iv or iv
            priced["delta"] = row.delta if row.delta is not None else priced["delta"]
        with self.store.lock:
            row = self.store.db.execute(
                "SELECT best_bid FROM option_position_peaks WHERE position_id=?", (pos["id"],)).fetchone()
        best = max(bid, row["best_bid"] if row else 0.0)
        # Expiry itself is settled separately, on the official close.
        left = max(_minutes(_session_close_or_regular(pos["expiry"]), now), 0.01)
        reason = "drawdown_halt" if self._state().get("halted") else exit_reason(
            LIMITS, entry=pos["entry_premium"], bid=bid, best_bid=best, minutes_to_expiry=left,
            reversed_signal=kind in {"call", "put"} and kind != pos["option_type"] and strength >= 0.55)
        if reason:
            return self._close_position(pos, bid, snapshot["spot"], reason)
        with self.store.transaction() as db:
            db.execute("UPDATE option_positions SET last_premium=?,last_spot=?,last_mark_time=?,iv=?,delta=? WHERE id=?",
                       (bid, snapshot["spot"], time.time(), iv, priced["delta"], pos["id"]))
            db.execute("INSERT OR REPLACE INTO option_position_peaks VALUES (?,?)", (pos["id"], best))
        return {"action": "holding", "position": {**pos, "last_premium": bid, "last_spot": snapshot["spot"]}}

    async def _report_close(self, symbol: str, position: dict) -> None:
        await self._notify(f"Options PAPER closed: {symbol} | {position['exit_reason']} | P/L {position['pnl']:.2f} USD",
                           position["id"] + ":close")

    async def _notify(self, text: str, key: str):
        rid = str(uuid.uuid5(uuid.NAMESPACE_URL, "options-paper:" + key))
        return await self.bridge.send(self.owner_chat_id, text, rid, _options_notice=True)

    async def _process_symbol(self, symbol: str, slot: int) -> dict:
        snapshot = await self.feed.snapshot(symbol)
        settled = self._settle_expired(symbol, snapshot)
        if settled:
            if settled["action"] == "closed":
                self._record_decision(symbol, slot, "closed", "expiry")
                await self._report_close(symbol, settled["position"])
            return settled
        if snapshot.get("market_open") is False:
            if self._record_decision(symbol, slot, "hold", "regular market session is closed or underlying data is stale"):
                return {"action": "hold", "symbol": symbol, "reason": "market_closed"}
            return {"action": "already_decided", "symbol": symbol}
        kind, strength, signal_reason = _signal(snapshot["closes_5m"])
        if self.model_ensemble is not None:
            try:
                ensemble = await asyncio.to_thread(self.model_ensemble.evaluate, snapshot, kind, strength)
                self._record_model_signal(symbol, slot, ensemble)
                kind, strength, signal_reason = ensemble.kind, ensemble.confidence, ensemble.reason
            except Exception as exc:
                self.last_error = f"Options model ensemble failed: {str(exc)[:160]}"
        now = datetime.fromtimestamp(snapshot.get("timestamp", time.time()), NY)
        marked = await self._mark_or_close(symbol, snapshot, kind, strength, now)
        if marked:
            self._record_decision(symbol, slot, marked["action"], marked["position"].get("exit_reason") or "position marked")
            if marked["action"] == "closed":
                await self._report_close(symbol, marked["position"])
            return marked
        if not self.running():
            return {"action": "stopped", "symbol": symbol}
        if not self._record_decision(symbol, slot, kind, signal_reason):
            return {"action": "already_decided", "symbol": symbol}
        if kind == "hold":
            return {"action": "hold", "symbol": symbol, "reason": signal_reason}
        close_at = session_close_at(now.astimezone(NY).date())
        state = self._desk_state(_minutes(close_at, now) if close_at else 0.0)
        blocked = entry_block(LIMITS, state, kind)
        if blocked:
            return {"action": "hold", "symbol": symbol, "reason": blocked}
        iv = _implied_volatility(snapshot)
        expiry = _expiry(strength, now)
        contract = await self._price_entry(symbol, kind, float(snapshot["spot"]), expiry, iv, now)
        if contract is None:
            return {"action": "hold", "symbol": symbol, "reason": "no fresh option quote for this expiry"}
        ask, bid, iv = contract["ask"], contract["bid"], contract["iv"]
        if (ask - bid) / ask > LIMITS.max_spread_fraction:
            return {"action": "hold", "symbol": symbol, "reason": "spread is too wide for this premium"}
        contracts = size_contracts(LIMITS, state.equity, state.open_risk, self._cost_per_contract(ask))
        if contracts < 1:
            return {"action": "hold", "symbol": symbol, "reason": "paper risk budget cannot buy one contract"}
        pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"paper-option:{symbol}:{slot}"))
        with self.store.transaction() as db:
            db.execute("""INSERT INTO option_positions
                (id,symbol,option_type,strike,expiry,contracts,multiplier,entry_premium,entry_spot,entry_time,
                 signal_strength,delta,iv,settlement,style,status,last_premium,last_spot,last_mark_time)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'open',?,?,?)""",
                (pid, symbol, kind, contract["strike"], expiry, contracts, MULTIPLIER, ask,
                 snapshot["spot"], time.time(), strength, contract["delta"], iv, contract["settlement"],
                 contract["style"], bid, snapshot["spot"], time.time()))
            db.execute("INSERT INTO option_position_sources VALUES (?,?)", (pid, self.source()))
        with self.store.lock:
            position = dict(self.store.db.execute("SELECT * FROM option_positions WHERE id=?", (pid,)).fetchone())
        await self._notify(f"Options PAPER opened: {symbol} {kind.upper()} {contract['strike']:g} exp {expiry} | ask {ask:.2f} ({self.source()}) | x{contracts}", pid + ":open")
        return {"action": "opened", "position": position}

    def position_by_id(self, position_id: str) -> dict | None:
        with self.store.lock:
            row = self.store.db.execute("SELECT * FROM option_positions WHERE id=?", (position_id,)).fetchone()
        return dict(row) if row else None

    def _open_for_symbol(self, symbol: str) -> bool:
        with self.store.lock:
            row = self.store.db.execute(
                "SELECT 1 FROM option_positions WHERE status='open' AND symbol=?", (symbol,)).fetchone()
        return row is not None

    async def quote_paper_contract(self, symbol: str, option_type: str) -> dict:
        """Price one contract on the desk's source. This does not insert a position."""
        symbol = str(symbol or "").upper()
        option_type = str(option_type or "").lower()
        if symbol not in SYMBOLS or option_type not in {"call", "put"}:
            raise OptionsPaperError("المعاينة الورقية تدعم SPY أو SPX، وcall أو put فقط.")
        snapshot = await self.feed.snapshot(symbol)
        kind, strength, reason = _signal(snapshot["closes_5m"])
        iv = _implied_volatility(snapshot)
        now = datetime.fromtimestamp(snapshot.get("timestamp", time.time()), NY)
        expiry = _expiry(max(strength, 0.5), now)
        contract = await self._price_entry(symbol, option_type, float(snapshot["spot"]), expiry, iv, now)
        if contract is None:
            raise OptionsPaperError("لا يوجد سعر حديث لعقد مناسب من مصدر البيانات الآن.")
        ask, iv = float(contract["ask"]), float(contract["iv"])
        self._previews = {(symbol, option_type, float(contract["strike"]), expiry): (float(contract["bid"]), time.time())}
        # The owner chooses the moment, so the session-timing rule is not applied here.
        state = self._desk_state()
        contracts = size_contracts(LIMITS, state.equity, state.open_risk, self._cost_per_contract(ask))
        block = ("open paper position already exists" if self._open_for_symbol(symbol)
                 else "regular market session is closed or underlying data is stale" if snapshot.get("market_open") is False
                 else entry_block(LIMITS, state, option_type)
                 or ("paper risk budget cannot buy one contract" if contracts < 1 else ""))
        return {
            "paper_only": True,
            "executed": False,
            "symbol": symbol,
            "option_type": option_type,
            "strike": float(contract["strike"]),
            "expiry": expiry,
            "premium": round(ask, 4),
            "delta": round(float(contract["delta"]), 4),
            "iv": round(float(iv), 4),
            "spot": float(snapshot["spot"]),
            "contracts": contracts,
            "multiplier": MULTIPLIER,
            "quote_source": self.source(),
            "style": contract["style"],
            "settlement": contract["settlement"],
            "signal": kind,
            "signal_strength": round(float(strength), 4),
            "signal_reason": reason,
            "market_open": bool(snapshot.get("market_open")),
            "can_open": not block,
            "block_reason": block,
        }

    def commit_paper_trade(self, chat_id: int, proposal: dict) -> dict:
        """Record a previously priced paper contract. No broker and no cash movement."""
        from .ai_settings import owner_chat_id
        if chat_id != owner_chat_id(self.config):
            raise OptionsPaperError("Paper trades are restricted to the owner chat.")
        proposal_id = str(proposal.get("id") or "")
        if not re_proposal_id(proposal_id):
            raise OptionsPaperError("معرّف الصفقة الورقية غير صالح.")
        existing = self.position_by_id(proposal_id)
        if existing:
            return existing
        symbol = str(proposal.get("symbol") or "")
        option_type = str(proposal.get("option_type") or "")
        if symbol not in SYMBOLS or option_type not in {"call", "put"}:
            raise OptionsPaperError("الصفقة الورقية يجب أن تكون SPY أو SPX.")
        if self._open_for_symbol(symbol):
            raise OptionsPaperError("يوجد مركز ورقي مفتوح لهذا الرمز. لم يُفتح مركز جديد.")
        try:
            strike = float(proposal["strike"])
            premium = float(proposal["premium"])
            spot = float(proposal["spot"])
            delta = float(proposal["delta"])
            iv = float(proposal["iv"])
            contracts = int(proposal["contracts"])
            strength = float(proposal.get("signal_strength") or 0)
        except (KeyError, TypeError, ValueError):
            raise OptionsPaperError("بيانات الصفقة الورقية ناقصة.") from None
        expiry = str(proposal.get("expiry") or "")
        if (not all(math.isfinite(value) and value > 0 for value in (strike, premium, spot, iv))
                or not math.isfinite(delta) or not 1 <= contracts <= 10
                or not 0 <= strength <= 1
                or not _EXPIRY.fullmatch(expiry)
                or int(proposal.get("multiplier") or 0) != MULTIPLIER
                or proposal.get("style") not in {"european", "american"}
                or proposal.get("settlement") not in {"cash", "shares"}):
            raise OptionsPaperError("بيانات الصفقة الورقية غير صالحة.")
        # Limits may have tripped between the preview and the confirmation.
        state = self._desk_state()
        blocked = entry_block(LIMITS, state, option_type)
        if not blocked and contracts > size_contracts(LIMITS, state.equity, state.open_risk, self._cost_per_contract(premium)):
            blocked = "size exceeds the current risk budget"
        if blocked:
            raise OptionsPaperError(f"أوقفت إدارة المخاطر هذه الصفقة الورقية: {blocked}.")
        preview = self._previews.get((symbol, option_type, strike, expiry))
        if self.quotes is not None and (preview is None or time.time() - preview[1] > 15 * 60):
            raise OptionsPaperError("انتهت صلاحية السعر. اطلب معاينة جديدة.")
        mid = (premium - EXECUTION.min_half_spread
               if premium <= EXECUTION.min_half_spread * (1 + 1 / EXECUTION.half_spread_fraction)
               else premium / (1 + EXECUTION.half_spread_fraction))
        bid = preview[0] if self.quotes is not None else EXECUTION.sell(max(mid, 0.0))
        with self.store.transaction() as db:
            db.execute("""INSERT INTO option_positions
                (id,symbol,option_type,strike,expiry,contracts,multiplier,entry_premium,entry_spot,entry_time,
                 signal_strength,delta,iv,settlement,style,status,last_premium,last_spot,last_mark_time)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'open',?,?,?)""",
                (proposal_id, symbol, option_type, strike, expiry, contracts, MULTIPLIER, premium, spot,
                 time.time(), strength, delta, iv, proposal["settlement"], proposal["style"], bid, spot, time.time()))
            db.execute("INSERT INTO option_position_sources VALUES (?,?)", (proposal_id, self.source()))
        opened = self.position_by_id(proposal_id)
        if not opened:
            raise OptionsPaperError("تعذر حفظ الصفقة الورقية.")
        return opened

    async def once(self, *, symbols=SYMBOLS, force_new_slot: bool = False) -> dict:
        async with self.lock:
            # Stopping blocks new entries. Open positions still need their exits.
            if not self.running() and not self.positions():
                return {"action": "stopped"}
            if self.bridge.poll_error or self.bridge.last_poll_ok is None or time.time() - self.bridge.last_poll_ok > 120:
                return {"action": "unhealthy_receiver"}
            if not self.store.owns_lease(self.bridge.owner):
                return {"action": "unhealthy_receiver"}
            slot = self._slot(force_new_slot)
            selected = tuple(symbol for symbol in symbols if symbol in SYMBOLS)
            self.last_error = None
            self._day_start_equity()
            results = []
            for symbol in selected:
                try:
                    results.append(await self._process_symbol(symbol, slot))
                except Exception as exc:
                    # One symbol's feed failure must not leave the other unmanaged.
                    detail = str(exc)[:160] if isinstance(exc, (OptionsPaperError, AlpacaDataError)) else exc.__class__.__name__
                    self.last_error = f"{symbol}: {detail}"
                    results.append({"action": "error", "symbol": symbol, "reason": detail})
            await self._check_drawdown()
            if len(selected) == 1:
                return results[0] if results else {"action": "already_decided"}
            return {"action": "cycle", "results": results}

    async def run(self):
        await asyncio.gather(self._run_intraday(), self.daily.run())

    async def _run_intraday(self):
        while not self.bridge.stop.is_set():
            delay = INTERVAL_SECONDS
            try:
                if self.running() or self.positions():
                    await self.once()
            except Exception as exc:
                self.last_error = str(exc)[:200] if isinstance(exc, OptionsPaperError) else "Options paper cycle failed."
                delay = 30
            try:
                await asyncio.wait_for(self.bridge.stop.wait(), timeout=delay)
            except TimeoutError:
                pass

    async def close(self):
        await self.daily.close()
        close = getattr(self.feed, "close", None)
        if close:
            await close()
