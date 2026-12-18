"""Local close-price files. This reader never opens a network connection."""
from __future__ import annotations

import csv
import math
from pathlib import Path

from .config import normalize_symbol
from .errors import AlertSafetyError, SignalInputError

_MAX_BYTES = 2_000_000
_CLOSE_COLUMNS = ("close", "adj_close", "adjusted_close")


class CsvPriceSource:
    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def prices(self, symbol: str) -> list[float]:
        symbol = normalize_symbol(symbol)
        root = self.directory.resolve()
        path = (root / f"{symbol}.csv").resolve()
        if path.parent != root:
            raise AlertSafetyError("Price file must stay inside the configured directory.")
        if not path.is_file():
            raise SignalInputError(f"No local price file for {symbol}.")
        if path.stat().st_size > _MAX_BYTES:
            raise SignalInputError(f"Local price file for {symbol} is too large.")
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                fieldnames = [name.strip().lower() for name in (reader.fieldnames or [])]
                column = next((name for name in _CLOSE_COLUMNS if name in fieldnames), None)
                if column is None:
                    raise SignalInputError(f"Local price file for {symbol} needs a close column.")
                closes: list[float] = []
                for row in reader:
                    lowered = {str(key).strip().lower(): value for key, value in row.items() if key is not None}
                    close = float(lowered[column])
                    if not math.isfinite(close) or close <= 0:
                        raise SignalInputError(f"Local price file for {symbol} contains an invalid close.")
                    closes.append(close)
        except SignalInputError:
            raise
        except (OSError, ValueError, csv.Error):
            raise SignalInputError(f"Local price file for {symbol} could not be read.") from None
        if len(closes) < 2:
            raise SignalInputError(f"Local price file for {symbol} needs at least two closes.")
        return closes
