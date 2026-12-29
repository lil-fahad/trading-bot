"""Once-a-day paper options desk on published end-of-day quotes.

Source: the public DoltHub databases ``post-no-preference/options`` and
``/stocks``, read through DoltHub's SQL API. No key, no account, and no other
data provider. No order is ever sent.

A contract chosen on one published day is bought at the ask of the next one and
sold at the bid about two weeks later. The rule is a plain trend vote. It has
not shown an edge: see docs/evidence/options-liquid-v2.md.
"""
from __future__ import annotations

import asyncio
import json
import math
import re
import time
import uuid
from datetime import date, timedelta

import httpx

from options_desk.manager import DeskLimits, drawdown_breached, size_contracts

from .nyse import session_close_at

API = "https://www.dolthub.com/api/v1alpha1/post-no-preference"
SYMBOLS = ("SPY", "AAPL", "MSFT", "NVDA", "AMD", "AMZN", "META", "TSLA")
STARTING_CASH = 100_000.0
MULTIPLIER, FEE = 100, 0.65
LIMITS = DeskLimits(risk_per_trade=0.01, max_open_risk=0.05, max_drawdown=0.15, max_spread_fraction=0.05)
MAX_POSITIONS = 5
HOLD_DAYS = 14
CHECK_SECONDS = 3600
TREND_SPANS = (63, 126, 252)
_STATE = "daily_options_state"
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}")


class DailyOptionsError(ValueError):
    pass


class DoltQuotes:
    def __init__(self, client: httpx.AsyncClient | None = None, attempts: int = 3, pause: float = 5.0):
        self.client = client or httpx.AsyncClient(timeout=90, follow_redirects=False, trust_env=False,
                                                 headers={"User-Agent": "personal-paper-research/1.0"})
        self.attempts, self.pause = attempts, pause

    async def query(self, database: str, sql: str) -> list[dict]:
        reason = "no attempt"
        for attempt in range(self.attempts):
            if attempt:
                await asyncio.sleep(self.pause * 2 ** attempt)
            try:
                response = await self.client.get(f"{API}/{database}/master", params={"q": sql})
                payload = response.json() if response.status_code == 200 else {}
            except (httpx.HTTPError, ValueError) as exc:
                reason = exc.__class__.__name__
                continue
            status = payload.get("query_execution_status")
            if status == "Success":
                return payload.get("rows") or []
            # A row-limited answer is incomplete, so it is refused like any failure.
            reason = f"HTTP {response.status_code}" if response.status_code != 200 else str(status)
        raise DailyOptionsError(f"DoltHub query failed ({reason}).")

    async def latest_day(self) -> str:
        rows = await self.query("options", "SELECT date FROM option_chain ORDER BY date DESC LIMIT 1")
        if not rows or not _DAY.match(str(rows[0].get("date"))):
            raise DailyOptionsError("DoltHub returned no published day.")
        return str(rows[0]["date"])[:10]

    async def chain(self, symbol: str, day: str) -> list[dict]:
        """Usable quotes: a real two-sided market with a positive ask."""
        last = (date.fromisoformat(day) + timedelta(days=46)).isoformat()
        rows = await self.query("options", "SELECT expiration,strike,call_put,bid,ask,delta,vol FROM option_chain "
                                f"WHERE date='{day}' AND act_symbol='{symbol}' AND expiration<='{last}'")
        out = []
        for row in rows:
            try:
                item = {"expiry": str(row["expiration"])[:10], "kind": str(row["call_put"]).lower(),
                        **{name: float(row[name]) for name in ("strike", "bid", "ask")},
                        "delta": float(row["delta"] or 0), "iv": float(row["vol"] or 0)}
            except (KeyError, TypeError, ValueError):
                continue
            if item["kind"] in {"call", "put"} and all(map(math.isfinite, (item["strike"], item["bid"], item["ask"]))) \
                    and item["ask"] > 0 and 0 <= item["bid"] <= item["ask"]:
                out.append(item)
        return out

    async def closes(self, symbols, days) -> dict[tuple[str, str], float]:
        names, dates = ",".join(f"'{s}'" for s in symbols), ",".join(f"'{d}'" for d in days)
        rows = await self.query("stocks", f"SELECT date,act_symbol,close FROM ohlcv WHERE date IN ({dates}) AND act_symbol IN ({names})")
        return {(row["act_symbol"], str(row["date"])[:10]): float(row["close"]) for row in rows if row.get("close")}

    async def splits(self, symbols, since: str) -> list[tuple[str, str, float]]:
        names = ",".join(f"'{s}'" for s in symbols)
        rows = await self.query("stocks", f"SELECT act_symbol,ex_date,to_factor,for_factor FROM split WHERE act_symbol IN ({names}) AND ex_date>='{since}'")
        return [(row["act_symbol"], str(row["ex_date"])[:10], float(row["to_factor"]) / float(row["for_factor"])) for row in rows]

    async def close(self) -> None:
        await self.client.aclose()


def sessions_back(day: str, count: int) -> str:
    current = date.fromisoformat(day)
    while count:
        current -= timedelta(days=1)
        if session_close_at(current) is not None:
            count -= 1
    return current.isoformat()


def trend(symbol: str, day: str, past: list[str], closes: dict, splits: list) -> str | None:
    """Majority of the 3, 6, and 12 month directions, adjusted for splits."""
    now, votes = closes.get((symbol, day)), 0
    if not now:
        return None
    for earlier in past:
        old = closes.get((symbol, earlier))
        if not old:
            return None
        for name, ex_date, ratio in splits:
            if name == symbol and earlier < ex_date <= day:
                old /= ratio
        votes += 1 if now > old else -1
    return "call" if votes > 0 else "put"


def choose(chain: list[dict], kind: str, day: str) -> dict | None:
    today, best = date.fromisoformat(day), None
    for row in chain:
        days, delta = (date.fromisoformat(row["expiry"]) - today).days, abs(row["delta"])
        if row["kind"] != kind or not 21 <= days <= 45 or not 0.25 <= delta <= 0.60 or row["bid"] <= 0:
            continue
        if (row["ask"] - row["bid"]) / row["ask"] > LIMITS.max_spread_fraction:
            continue
        gap = (abs(days - 28) / 28 + abs(delta - 0.40), row["expiry"], row["strike"])
        if best is None or gap < best[0]:
            best = (gap, row)
    return best[1] if best else None


def find(chain: list[dict], trade: dict) -> dict | None:
    return next((row for row in chain if row["kind"] == trade["kind"] and row["expiry"] == trade["expiry"]
                 and abs(row["strike"] - trade["strike"]) < 1e-6), None)


def neighbour_bid(chain: list[dict], trade: dict) -> float | None:
    """A low estimate between the nearest quoted strikes of the same expiry."""
    rows = sorted((r["strike"], r["bid"]) for r in chain if r["kind"] == trade["kind"] and r["expiry"] == trade["expiry"] and r["bid"] > 0)
    below = [r for r in rows if r[0] < trade["strike"]]
    above = [r for r in rows if r[0] > trade["strike"]]
    if not below or not above:
        return None
    (low, a), (high, b) = below[-1], above[0]
    weight = (trade["strike"] - low) / (high - low)
    return math.exp((1 - weight) * math.log(a) + weight * math.log(b))


class DailyOptionsDesk:
    def __init__(self, bridge, quotes: DoltQuotes | None = None):
        self.bridge, self.store = bridge, bridge.store
        self.quotes = quotes or DoltQuotes()
        self.lock = asyncio.Lock()
        self.last_error: str | None = None
        self._cache: dict[tuple[str, str], list[dict]] = {}
        with self.store.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS daily_option_trades (
                id TEXT PRIMARY KEY, symbol TEXT NOT NULL, kind TEXT NOT NULL, strike REAL NOT NULL, expiry TEXT NOT NULL,
                status TEXT NOT NULL, decided_on TEXT NOT NULL, contracts INTEGER NOT NULL DEFAULT 0,
                entry_date TEXT, entry_ask REAL, last_bid REAL, last_date TEXT, exit_date TEXT, exit_bid REAL,
                reason TEXT, pnl REAL)""")

    @property
    def owner_chat_id(self) -> int:
        return self.bridge.config.allowed_chat_ids[0]

    def _state(self) -> dict:
        try:
            return json.loads(self.store.get(_STATE, "{}"))
        except json.JSONDecodeError:
            return {}

    def running(self) -> bool:
        return self._state().get("running") is True

    def set_running(self, chat_id: int, running: bool) -> None:
        if chat_id != self.owner_chat_id:
            raise DailyOptionsError("Daily options controls are restricted to the owner chat.")
        state = {**self._state(), "running": bool(running)}
        if running:
            state.update(halted=False, peak=self.equity())
        self.store.set(_STATE, json.dumps(state, sort_keys=True))

    def trades(self, *statuses: str) -> list[dict]:
        marks = ",".join("?" * len(statuses))
        with self.store.lock:
            rows = self.store.db.execute(
                f"SELECT * FROM daily_option_trades WHERE status IN ({marks}) ORDER BY decided_on DESC, symbol", statuses).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _open_value(trade: dict) -> float:
        """Profit if sold at the last bid, with both fees."""
        return ((trade["last_bid"] - trade["entry_ask"]) * MULTIPLIER - 2 * FEE) * trade["contracts"]

    def equity(self) -> float:
        closed = sum(trade["pnl"] or 0.0 for trade in self.trades("closed"))
        return STARTING_CASH + closed + sum(self._open_value(trade) for trade in self.trades("open"))

    def status(self) -> dict:
        state, closed = self._state(), self.trades("closed")
        return {"running": self.running(), "halted": bool(state.get("halted")), "last_day": state.get("last_day"),
                "equity": round(self.equity(), 2), "open": self.trades("open"), "pending": self.trades("pending"),
                "closed": len(closed), "wins": sum(t["pnl"] > 0 for t in closed),
                "realized": round(sum(t["pnl"] for t in closed), 2), "last_error": self.last_error}

    async def _chain(self, symbol: str, day: str) -> list[dict]:
        # Kept until the day is stored, so a retry repeats only what failed.
        if (symbol, day) not in self._cache:
            self._cache[(symbol, day)] = await self.quotes.chain(symbol, day)
        return self._cache[(symbol, day)]

    async def step(self, day: str) -> list[str]:
        """Handle one published day. Everything is read first, then stored at once."""
        state = self._state()
        if session_close_at(date.fromisoformat(day)) is None or day <= str(state.get("last_day") or ""):
            return []
        live, pending = self.trades("open"), self.trades("pending")
        past = [sessions_back(day, span) for span in TREND_SPANS]
        expired = sorted({t["expiry"] for t in live if t["expiry"] < day})
        closes = await self.quotes.closes(SYMBOLS, [day, *past, *expired])
        if ("SPY", day) not in closes:
            raise DailyOptionsError(f"Stock closes for {day} are not published yet.")
        splits = await self.quotes.splits(SYMBOLS, min(past))
        wanted = SYMBOLS if state.get("running") and not state.get("halted") else {t["symbol"] for t in [*live, *pending]}
        chains = {symbol: await self._chain(symbol, day) for symbol in wanted}
        updates, notes = [], []

        def finish(trade: dict, bid: float, reason: str) -> None:
            trade.update(last_bid=bid, status="closed")
            pnl = 0.0 if reason == "split" else self._open_value(trade)
            updates.append(("UPDATE daily_option_trades SET status='closed',exit_date=?,exit_bid=?,last_bid=?,last_date=?,reason=?,pnl=? WHERE id=?",
                            (day, bid, bid, day, reason, pnl, trade["id"])))
            trade["pnl"] = pnl
            notes.append(f"أُغلق {self._name(trade)} بسعر {bid:.2f} | {reason} | {pnl:+.2f} USD")

        for trade in live:
            chain, quote = chains[trade["symbol"]], find(chains[trade["symbol"]], trade)
            due = state.get("halted") or (date.fromisoformat(day) - date.fromisoformat(trade["entry_date"])).days >= HOLD_DAYS
            if any(name == trade["symbol"] and trade["entry_date"] < ex <= day for name, ex, _ in splits):
                # The contract was re-struck, so its quotes no longer line up. Void it rather than guess.
                finish(trade, trade["entry_ask"], "split")
            elif trade["expiry"] < day:
                close = closes.get((trade["symbol"], trade["expiry"]))
                if close is None:
                    raise DailyOptionsError(f"No {trade['symbol']} close on {trade['expiry']} to settle with.")
                sign = 1 if trade["kind"] == "call" else -1
                finish(trade, max(sign * (close - trade["strike"]), 0.0), "expiry")
            elif due and quote:
                finish(trade, quote["bid"], "two_weeks" if not state.get("halted") else "drawdown_halt")
            elif due and (estimate := neighbour_bid(chain, trade)) is not None:
                finish(trade, estimate, "two_weeks_estimated")
            elif quote:
                trade["last_bid"] = quote["bid"]
                updates.append(("UPDATE daily_option_trades SET last_bid=?,last_date=? WHERE id=?", (quote["bid"], day, trade["id"])))

        still = [trade for trade in live if trade["status"] == "open"]
        realized = sum(t["pnl"] or 0.0 for t in self.trades("closed")) + sum(t["pnl"] for t in live if t["status"] == "closed")
        equity = STARTING_CASH + realized + sum(self._open_value(t) for t in still)
        peak = max(float(state.get("peak") or equity), equity)
        halted = bool(state.get("halted")) or drawdown_breached(LIMITS, equity, peak)
        if halted and not state.get("halted"):
            notes.append(f"توقف المكتب اليومي: التراجع بلغ {1 - equity / peak:.1%}. أرسل /dailyon لإعادة التشغيل.")

        for order in pending:
            quote, contracts = find(chains[order["symbol"]], order), 0
            if quote and quote["bid"] > 0 and (quote["ask"] - quote["bid"]) / quote["ask"] <= LIMITS.max_spread_fraction \
                    and state.get("running") and not halted and len(still) < MAX_POSITIONS:
                risk = sum(t["last_bid"] * MULTIPLIER * t["contracts"] for t in still)
                contracts = size_contracts(LIMITS, equity, risk, quote["ask"] * MULTIPLIER + 2 * FEE)
            if contracts:
                order.update(status="open", contracts=contracts, entry_ask=quote["ask"], last_bid=quote["bid"])
                still.append(order)
                updates.append(("UPDATE daily_option_trades SET status='open',contracts=?,entry_date=?,entry_ask=?,last_bid=?,last_date=? WHERE id=?",
                                (contracts, day, quote["ask"], quote["bid"], day, order["id"])))
                notes.append(f"شراء تجريبي {self._name(order)} ×{contracts} بسعر {quote['ask']:.2f}")
            else:
                updates.append(("UPDATE daily_option_trades SET status='cancelled',reason='no usable quote or risk budget' WHERE id=?", (order["id"],)))

        if state.get("running") and not halted:
            held, free = {t["symbol"] for t in still}, MAX_POSITIONS - len(still)
            for symbol in SYMBOLS:
                if free <= 0:
                    break
                kind = None if symbol in held else trend(symbol, day, past, closes, splits)
                contract = choose(chains[symbol], kind, day) if kind else None
                if contract is None or size_contracts(LIMITS, equity, 0.0, contract["ask"] * MULTIPLIER + 2 * FEE) < 1:
                    continue
                free -= 1
                updates.append(("INSERT OR IGNORE INTO daily_option_trades (id,symbol,kind,strike,expiry,status,decided_on) VALUES (?,?,?,?,?,'pending',?)",
                                (str(uuid.uuid5(uuid.NAMESPACE_URL, f"daily-option:{symbol}:{day}")), symbol, kind, contract["strike"], contract["expiry"], day)))
        with self.store.transaction() as db:
            for sql, values in updates:
                db.execute(sql, values)
        # Read again: the owner may have switched the desk while quotes were loading.
        self.store.set(_STATE, json.dumps({**self._state(), "last_day": day, "peak": peak, "halted": halted}, sort_keys=True))
        self._cache.clear()
        return notes

    @staticmethod
    def _name(trade: dict) -> str:
        return f"{trade['symbol']} {trade['kind'].upper()} {trade['strike']:g} {trade['expiry']}"

    async def once(self) -> list[str] | None:
        """One check of the source. None means the desk was off or not ready to look."""
        async with self.lock:
            if not self.running() and not self.trades("open", "pending"):
                return None
            if self.bridge.poll_error or self.bridge.last_poll_ok is None or time.time() - self.bridge.last_poll_ok > 120:
                return None
            if not self.store.owns_lease(self.bridge.owner):
                return None
            day = await self.quotes.latest_day()
            notes = await self.step(day)
            self.last_error = None
        if notes:
            rid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"daily-options:{day}"))
            await self.bridge.send(self.owner_chat_id, f"مكتب العقود اليومي (Paper) — أسعار {day}\n" + "\n".join(notes), rid, _options_notice=True)
        return notes

    async def run(self) -> None:
        while not self.bridge.stop.is_set():
            delay = 60
            try:
                if await self.once() is not None:
                    delay = CHECK_SECONDS
            except Exception as exc:
                self.last_error = str(exc)[:200] if isinstance(exc, DailyOptionsError) else exc.__class__.__name__
                delay = 900
            try:
                await asyncio.wait_for(self.bridge.stop.wait(), timeout=delay)
            except TimeoutError:
                pass

    async def close(self) -> None:
        await self.quotes.close()


def status_text(status: dict) -> str:
    lines = ["مكتب العقود اليومي (Paper) — مصدر الأسعار: DoltHub، نهاية اليوم",
             "الحالة: " + ("متوقف بسبب التراجع — /dailyon" if status["halted"] else "يعمل" if status["running"] else "متوقف — /dailyon للتشغيل"),
             f"آخر يوم مقروء: {status['last_day'] or 'لا يوجد بعد'}",
             f"القيمة: {status['equity']:.2f} USD | المغلقة: {status['closed']} (رابحة {status['wins']}) | المحقق: {status['realized']:+.2f} USD"]
    lines += [f"مفتوح: {DailyOptionsDesk._name(t)} ×{t['contracts']} | شراء {t['entry_ask']:.2f} الآن {t['last_bid']:.2f}" for t in status["open"]]
    lines += [f"ينتظر سعر اليوم التالي: {DailyOptionsDesk._name(t)}" for t in status["pending"]]
    if status["last_error"]:
        lines.append(f"آخر خطأ: {status['last_error']}")
    return "\n".join(lines + ["استراتيجية قيد التجربة ولم تثبت ربحيتها. لا تُرسل أوامر حقيقية."])
