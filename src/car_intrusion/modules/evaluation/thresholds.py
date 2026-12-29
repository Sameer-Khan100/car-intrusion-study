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


def joint_thresholds(*scores: np.ndarray, allowed: int) -> tuple[float, ...]:
    """Thresholds for "any one fires" that share one budget.

    All detectors get the same number of alarms on the normal scores, and that number is
    raised for as long as windows flagged by at least one of them stay within the budget.
    """
    best = tuple(threshold_for(s, 0) for s in scores)
    for each in range(1, allowed + 1):
        limits = tuple(threshold_for(s, each) for s in scores)
        flagged = np.any([s > t for s, t in zip(scores, limits, strict=True)], axis=0)
        if flagged.sum() > allowed:
            break
        best = limits
    return best
