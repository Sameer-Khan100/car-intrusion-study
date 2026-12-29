"""Intervals and tests with the recording as the unit, because windows are not independent."""

import math
from itertools import combinations

import numpy as np
import pandas as pd

from car_intrusion.core.config import SEED

_RESAMPLES = 10_000


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion."""
    rate = successes / total
    centre = rate + z * z / (2 * total)
    spread = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale)


def exact_mcnemar(only_first: int, only_second: int) -> float:
    """Two-sided p-value for paired yes/no outcomes."""
    total = only_first + only_second
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2**total)


def caught_intervals(recordings: pd.DataFrame) -> pd.DataFrame:
    """Recordings caught in at least half of the rotations, with a 95% Wilson interval."""
    rows = []
    for key, part in recordings.groupby(["method", "budget", "group"], sort=False):
        caught, total = int((part["caught"] >= 0.5).sum()), len(part)
        low, high = wilson(caught, total)
        rows.append((*key, caught, total, caught / total, low, high))
    columns = ["method", "budget", "group", "caught", "recordings", "share", "low", "high"]
    return pd.DataFrame(rows, columns=columns)


def compare_methods(recordings: pd.DataFrame) -> pd.DataFrame:
    """Every pair of methods on the same recordings, with an exact McNemar test."""
    rows = []
    for (budget, group), part in recordings.groupby(["budget", "group"], sort=False):
        table = part.pivot(index="recording", columns="method", values="caught") >= 0.5
        for first, second in combinations(dict.fromkeys(part["method"]), 2):
            only_first = int((table[first] & ~table[second]).sum())
            only_second = int((~table[first] & table[second]).sum())
            p = exact_mcnemar(only_first, only_second)
            rows.append((budget, group, first, second, only_first, only_second, p))
    columns = ["budget", "group", "first", "second", "only_first", "only_second", "p"]
    return pd.DataFrame(rows, columns=columns)


def false_alarm_spread(per_fold: pd.DataFrame) -> pd.DataFrame:
    """How the rate varies over the held-out recordings, with a bootstrap over recordings."""
    generator = np.random.default_rng(SEED)
    rows = []
    for key, part in per_fold.groupby(["method", "budget"], sort=False):
        alarms, hours = part["false_alarms"].to_numpy(), part["hours"].to_numpy()
        pick = generator.integers(0, len(part), (_RESAMPLES, len(part)))
        low, high = np.percentile(alarms[pick].sum(axis=1) / hours[pick].sum(axis=1), [2.5, 97.5])
        rates = alarms / hours
        worst = part["fold"].iloc[rates.argmax()] if alarms.any() else ""
        total = alarms.sum() / hours.sum()
        clean = int((alarms == 0).sum())
        rows.append((*key, total, low, high, clean, len(part), rates.max(), worst))
    columns = ["method", "budget", "false_alarms_per_hour", "low", "high"]
    columns += ["recordings_without", "recordings", "highest_rate", "highest_recording"]
    return pd.DataFrame(rows, columns=columns)
