"""Choose alarm thresholds from scores of normal driving only."""

import numpy as np


def allowed_alarms(budget: float, seconds: float) -> int:
    """Whole number of false alarms that stays within a budget per hour."""
    return int(budget * seconds / 3600 + 1e-9)


def threshold_for(scores: np.ndarray, allowed: int) -> float:
    """Lowest threshold with at most `allowed` scores strictly above it."""
    if allowed >= len(scores):
        return -np.inf
    return float(np.sort(scores)[::-1][allowed])


def joint_thresholds(first: np.ndarray, second: np.ndarray, allowed: int) -> tuple[float, float]:
    """Thresholds for "either one fires" that share one budget.

    Both detectors get the same number of alarms on the normal scores, and that number is
    raised for as long as windows flagged by at least one of them stay within the budget.
    """
    best = threshold_for(first, 0), threshold_for(second, 0)
    for each in range(1, allowed + 1):
        pair = threshold_for(first, each), threshold_for(second, each)
        if ((first > pair[0]) | (second > pair[1])).sum() > allowed:
            break
        best = pair
    return best
