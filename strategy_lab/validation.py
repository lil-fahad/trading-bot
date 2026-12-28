"""Statistics that ask whether a backtest is better than luck. Standard library only.

Sharpe ratios inside this module are per period unless a name says annual.

References: Bailey and Lopez de Prado, "The Sharpe Ratio Efficient Frontier"
(2012) and "The Deflated Sharpe Ratio" (2014); Bailey, Borwein, Lopez de Prado
and Zhu, "The Probability of Backtest Overfitting" (2015).
"""

from __future__ import annotations

import math
import random
import statistics
from itertools import combinations
from statistics import NormalDist
from typing import Mapping, Sequence

_NORMAL = NormalDist()
_EULER_GAMMA = 0.5772156649015329


def sharpe(returns: Sequence[float]) -> float:
    """Per-period Sharpe, zero risk-free rate. A flat series scores zero."""

    if len(returns) < 2:
        return 0.0
    deviation = statistics.stdev(returns)
    return statistics.fmean(returns) / deviation if deviation > 1e-15 else 0.0


def probabilistic_sharpe_ratio(returns: Sequence[float], benchmark: float = 0.0) -> float:
    """Probability that the true Sharpe exceeds ``benchmark``, given skew and fat tails."""

    count = len(returns)
    if count < 30:
        raise ValueError("At least 30 returns are needed.")
    observed = sharpe(returns)
    mean = statistics.fmean(returns)
    spread = statistics.pstdev(returns)
    if spread <= 1e-15:
        return 0.0
    skew = statistics.fmean(((value - mean) / spread) ** 3 for value in returns)
    kurtosis = statistics.fmean(((value - mean) / spread) ** 4 for value in returns)
    variance = 1.0 - skew * observed + (kurtosis - 1.0) / 4.0 * observed**2
    if variance <= 0:
        return 0.0
    return _NORMAL.cdf((observed - benchmark) * math.sqrt(count - 1) / math.sqrt(variance))


def expected_max_sharpe(trial_sharpes: Sequence[float], trials: int | None = None) -> float:
    """Best Sharpe expected from skill-less trials with this much dispersion."""

    count = len(trial_sharpes) if trials is None else trials
    if count < 2 or len(trial_sharpes) < 2:
        return 0.0
    spread = statistics.stdev(trial_sharpes)
    return spread * (
        (1.0 - _EULER_GAMMA) * _NORMAL.inv_cdf(1.0 - 1.0 / count)
        + _EULER_GAMMA * _NORMAL.inv_cdf(1.0 - 1.0 / (count * math.e))
    )


def deflated_sharpe_ratio(
    returns: Sequence[float], trial_sharpes: Sequence[float], trials: int | None = None
) -> float:
    """Probabilistic Sharpe after paying for the number of strategies tried.

    ``trials`` must count every configuration ever tested, including discarded
    ones. Passing fewer makes the answer look better than it is.
    """

    return probabilistic_sharpe_ratio(returns, expected_max_sharpe(trial_sharpes, trials))


def block_bootstrap_mean(
    values: Sequence[float], *, block: int = 21, samples: int = 2000, seed: int = 7, level: float = 0.95
) -> dict[str, float]:
    """Circular block bootstrap for the mean, keeping short-range autocorrelation."""

    count = len(values)
    if count < 2 * block or block < 1 or samples < 100 or not 0 < level < 1:
        raise ValueError("Bootstrap needs two blocks of data, 100 samples, and a level in (0, 1).")
    prefix = [0.0]
    for value in [*values, *values[:block]]:
        prefix.append(prefix[-1] + value)
    rng = random.Random(seed)
    full, rest = divmod(count, block)
    means = []
    for _ in range(samples):
        total = 0.0
        for _ in range(full):
            start = rng.randrange(count)
            total += prefix[start + block] - prefix[start]
        if rest:
            start = rng.randrange(count)
            total += prefix[start + rest] - prefix[start]
        means.append(total / count)
    means.sort()
    tail = (1.0 - level) / 2.0
    return {
        "mean": statistics.fmean(values),
        "low": means[int(tail * (samples - 1))],
        "high": means[math.ceil((1.0 - tail) * (samples - 1))],
    }


def probability_of_backtest_overfitting(
    matrix: Mapping[str, Sequence[float]], *, blocks: int = 10
) -> float:
    """Share of data splits where the in-sample winner lands in the bottom half out of sample.

    Combinatorially symmetric cross-validation. 0.5 is what random picking gives.
    """

    names = list(matrix)
    if len(names) < 2 or blocks < 4 or blocks % 2:
        raise ValueError("PBO needs at least two strategies and an even number of blocks, four or more.")
    length = _common_length(matrix)
    size = length // blocks
    if size < 5:
        raise ValueError("Not enough returns for that many blocks.")
    stats = {
        name: [
            (sum(chunk), sum(value * value for value in chunk))
            for chunk in (matrix[name][index * size:(index + 1) * size] for index in range(blocks))
        ]
        for name in names
    }

    def score(name: str, chosen: Sequence[int]) -> float:
        total = sum(stats[name][index][0] for index in chosen)
        squares = sum(stats[name][index][1] for index in chosen)
        count = size * len(chosen)
        mean = total / count
        variance = (squares - count * mean * mean) / (count - 1)
        return mean / math.sqrt(variance) if variance > 1e-30 else 0.0

    overfit = 0
    splits = 0
    for train in combinations(range(blocks), blocks // 2):
        test = [index for index in range(blocks) if index not in train]
        winner = max(names, key=lambda name: score(name, train))
        winner_score = score(winner, test)
        others = [score(name, test) for name in names if name != winner]
        # Ties count half, so identical strategies score the neutral 0.5.
        beaten = sum(1.0 if winner_score > value else 0.5 if winner_score == value else 0.0 for value in others)
        rank = (beaten + 1.0) / (len(names) + 1.0)
        overfit += 1.0 if rank < 0.5 else 0.5 if rank == 0.5 else 0.0
        splits += 1
    return overfit / splits


def walk_forward_select(
    matrix: Mapping[str, Sequence[float]], *, train: int, test: int, gap: int = 0
) -> dict[str, object]:
    """Repeatedly pick the best trailing Sharpe, then hold it for the next ``test`` periods.

    ``gap`` periods between the two windows are skipped so that positions opened
    in training cannot overlap the first scored returns.
    """

    if train < 30 or test < 1 or gap < 0:
        raise ValueError("train must be at least 30, test at least 1, and gap non-negative.")
    length = _common_length(matrix)
    returns: list[float] = []
    picks: list[dict[str, object]] = []
    start = train + gap
    if start >= length:
        raise ValueError("Not enough returns for one out-of-sample window.")
    first = start
    while start < length:
        stop = min(start + test, length)
        window = slice(start - gap - train, start - gap)
        winner = max(matrix, key=lambda name: sharpe(matrix[name][window]))
        returns.extend(matrix[winner][start:stop])
        picks.append({"start": start, "stop": stop, "strategy": winner})
        start = stop
    return {"first": first, "returns": returns, "picks": picks}


def _common_length(matrix: Mapping[str, Sequence[float]]) -> int:
    lengths = {len(values) for values in matrix.values()}
    if len(lengths) != 1:
        raise ValueError("Every strategy must have the same number of returns.")
    return lengths.pop()
