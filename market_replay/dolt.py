"""Read-only client for the public DoltHub market databases.

Source: ``post-no-preference/options`` (end-of-day bid and ask by contract) and
``post-no-preference/stocks`` (daily bars), queried through DoltHub's SQL API.
Quotes are observed end-of-day values, never modelled ones. Responses are cached
on disk with their query, so a run can be repeated without the network.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

API = "https://www.dolthub.com/api/v1alpha1/post-no-preference"
PAGE = 1000


class DataError(RuntimeError):
    """The provider failed or returned something that must not be used."""


def _get(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "trading-bot-research/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.load(response)


class DoltClient:
    def __init__(
        self, cache_dir: Path, *, get: Callable[[str], dict] = _get, attempts: int = 5,
        pause: float = 0.2, sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._get, self._attempts, self._pause, self._sleep = get, attempts, pause, sleep
        self.requests = 0

    def query(self, database: str, sql: str) -> list[dict]:
        """Run one statement. Raises instead of returning partial data."""

        key = hashlib.sha256(f"{database}\n{sql}".encode()).hexdigest()[:32]
        path = self.cache_dir / f"{key}.json.gz"
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                return json.load(handle)["rows"]
        url = f"{API}/{database}/master?{urllib.parse.urlencode({'q': sql})}"
        reason = "no attempt"
        for attempt in range(self._attempts):
            if attempt:
                self._sleep(min(60.0, 2.0 ** attempt))
            self.requests += 1
            try:
                payload = self._get(url)
            except urllib.error.HTTPError as exc:
                reason = f"HTTP {exc.code}"
                if exc.code not in {408, 425, 429} and exc.code < 500:
                    break
                continue
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as exc:
                reason = exc.__class__.__name__
                continue
            status = payload.get("query_execution_status")
            if status in {"Success", "RowLimit"}:
                rows = payload.get("rows") or []
                temporary = path.with_suffix(".tmp")
                with gzip.open(temporary, "wt", encoding="utf-8") as handle:
                    json.dump({"database": database, "sql": sql, "retrieved": time.time(), "rows": rows}, handle)
                temporary.replace(path)
                self._sleep(self._pause)
                return rows
            reason = f"{status}: {str(payload.get('query_execution_message'))[:200]}"
            if status != "Timeout":
                break
        raise DataError(f"DoltHub query failed ({reason}): {sql[:160]}")

    def pages(self, database: str, select: str, where: str, order: tuple[str, ...]) -> Iterator[dict]:
        """Page by offset over a unique ordering, checking that no page repeats."""

        seen, offset = set(), 0
        while True:
            rows = self.query(
                database, f"SELECT {select} WHERE {where} ORDER BY {','.join(order)} LIMIT {PAGE} OFFSET {offset}"
            )
            for row in rows:
                key = tuple(row[name] for name in order)
                if key in seen:
                    raise DataError(f"Repeated row while paging: {key}")
                seen.add(key)
                yield row
            # The service may cap a page below the requested limit.
            if not rows:
                return
            if len(rows) < 100:
                return
            offset += len(rows)
