"""What happens on one attack recording."""

import math
from dataclasses import dataclass

import numpy as np

from car_intrusion.core.config import WINDOW_SECONDS
from car_intrusion.modules.dataset.schemas import ACCELERATOR, Recording
from car_intrusion.modules.windows.schemas import Windows


@dataclass(frozen=True)
class Detection:
    caught: bool
    delay: float  # seconds from the start of the attack to the first alarm, NaN if missed
    attacked_windows: int
    flagged_windows: int  # attacked windows with an alarm
    clean_windows: int
    clean_alarms: int  # alarms in the same recording outside the attack


def attack_mask(recording: Recording, windows: Windows) -> np.ndarray:
    """Windows under attack. The accelerator recordings are under attack from start to end."""
    if recording.group == ACCELERATOR:
        return np.ones(len(windows), dtype=bool)
    return windows.attacked


def detect(recording: Recording, windows: Windows, alarm: np.ndarray) -> Detection:
    """An alarm counts only in a window under attack, and it sounds when that window ends."""
    attacked = attack_mask(recording, windows)
    hits = np.flatnonzero(alarm & attacked)
    start = recording.interval[0] if recording.interval else 0.0
    delay = (hits[0] + 1) * WINDOW_SECONDS - start if len(hits) else math.nan
    return Detection(
        caught=len(hits) > 0,
        delay=delay,
        attacked_windows=int(attacked.sum()),
        flagged_windows=len(hits),
        clean_windows=int((~attacked).sum()),
        clean_alarms=int((alarm & ~attacked).sum()),
    )


def chance_of_catching(budget: float, windows: int) -> float:
    """Chance that random alarms at this budget hit at least one of the attacked windows."""
    rate = min(budget * WINDOW_SECONDS / 3600, 1.0)
    return 1 - (1 - rate) ** windows
