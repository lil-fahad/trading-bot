"""RSI, MACD, and Bollinger bands. Each value at index t uses closes[:t+1] only."""
from __future__ import annotations


def _as_floats(closes: list[float]) -> list[float]:
    return [float(value) for value in closes]


def ema(closes: list[float], period: int) -> list[float | None]:
    """SMA-seeded EMA. The first value sits at index period-1."""
    values = _as_floats(closes)
    out: list[float | None] = [None] * len(values)
    if period < 1 or len(values) < period:
        return out
    seed = sum(values[:period]) / period
    out[period - 1] = seed
    alpha = 2.0 / (period + 1.0)
    prev = seed
    for index in range(period, len(values)):
        prev = values[index] * alpha + prev * (1.0 - alpha)
        out[index] = prev
    return out


def rsi(closes: list[float], period: int = 14) -> list[float | None]:
    """Wilder RSI. The first reading is at index `period`."""
    values = _as_floats(closes)
    out: list[float | None] = [None] * len(values)
    if period < 1 or len(values) <= period:
        return out
    gains = []
    losses = []
    for index in range(1, period + 1):
        delta = values[index] - values[index - 1]
        gains.append(max(delta, 0.0))
        losses.append(max(-delta, 0.0))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    out[period] = _rsi_value(avg_gain, avg_loss)
    for index in range(period + 1, len(values)):
        delta = values[index] - values[index - 1]
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        out[index] = _rsi_value(avg_gain, avg_loss)
    return out


def _rsi_value(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def macd(closes: list[float], fast: int = 12, slow: int = 26, signal: int = 9) -> dict[str, list[float | None]]:
    """MACD line, signal, and histogram. Defaults are 12, 26, and 9."""
    values = _as_floats(closes)
    fast_ema = ema(values, fast)
    slow_ema = ema(values, slow)
    line: list[float | None] = []
    for index in range(len(values)):
        if fast_ema[index] is None or slow_ema[index] is None:
            line.append(None)
        else:
            line.append(fast_ema[index] - slow_ema[index])
    macd_values = [value for value in line if value is not None]
    macd_indexes = [index for index, value in enumerate(line) if value is not None]
    signal_on_line = ema(macd_values, signal)
    sig: list[float | None] = [None] * len(values)
    hist: list[float | None] = [None] * len(values)
    for position, index in enumerate(macd_indexes):
        if signal_on_line[position] is None:
            continue
        sig[index] = signal_on_line[position]
        hist[index] = line[index] - signal_on_line[position]
    return {"line": line, "signal": sig, "histogram": hist}


def bollinger(closes: list[float], period: int = 20, width: float = 2.0) -> dict[str, list[float | None]]:
    """Population Bollinger bands. The window ends at t and does not include t+1."""
    values = _as_floats(closes)
    mid: list[float | None] = [None] * len(values)
    upper: list[float | None] = [None] * len(values)
    lower: list[float | None] = [None] * len(values)
    percent_b: list[float | None] = [None] * len(values)
    if period < 1:
        return {"mid": mid, "upper": upper, "lower": lower, "percent_b": percent_b}
    for index in range(period - 1, len(values)):
        window = values[index - period + 1:index + 1]
        center = sum(window) / period
        variance = sum((item - center) ** 2 for item in window) / period
        deviation = variance ** 0.5
        mid[index] = center
        upper[index] = center + width * deviation
        lower[index] = center - width * deviation
        span = upper[index] - lower[index]
        percent_b[index] = 0.5 if span == 0 else (values[index] - lower[index]) / span
    return {"mid": mid, "upper": upper, "lower": lower, "percent_b": percent_b}


def covariates(closes: list[float]) -> list[dict[str, float] | None]:
    """Scaled RSI(14), MACD histogram, and Bollinger %b for a residual head.

    Chronos-Bolt tiny is univariate, so these series are covariates for the
    residual correction rather than inputs to the pretrained network.
    """
    values = _as_floats(closes)
    rsi_values = rsi(values)
    macd_values = macd(values)
    bands = bollinger(values)
    rows: list[dict[str, float] | None] = []
    for index, price in enumerate(values):
        if rsi_values[index] is None or macd_values["histogram"][index] is None or bands["percent_b"][index] is None:
            rows.append(None)
            continue
        rows.append({
            "rsi": (rsi_values[index] - 50.0) / 50.0,
            "macd_hist": macd_values["histogram"][index] / price if price else 0.0,
            "bb_percent_b": bands["percent_b"][index] - 0.5,
        })
    return rows
