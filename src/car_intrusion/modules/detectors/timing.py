"""Baseline: flag an ID that arrives too often or too rarely."""

import numpy as np

from car_intrusion.core.config import COUNT_STD_FLOOR
from car_intrusion.modules.windows.schemas import COUNT, Windows
from car_intrusion.modules.windows.service import align_ids


class TimingRule:
    """Score of a window: the largest deviation of any ID from its usual message count.

    IDs never seen in training have a usual count of zero.
    """

    def fit(self, normal: list[Windows]) -> None:
        self.ids = np.unique(np.concatenate([w.ids for w in normal]))
        counts = np.concatenate([align_ids(w, self.ids)[0][:, :, COUNT] for w in normal])
        self.mean = counts.mean(axis=0)
        self.std = np.maximum(counts.std(axis=0), COUNT_STD_FLOOR)

    def deviations(self, windows: Windows) -> np.ndarray:
        """Per window and ID, with one extra column for unknown IDs."""
        aligned, unknown = align_ids(windows, self.ids)
        known = np.abs(aligned[:, :, COUNT] - self.mean) / self.std
        return np.column_stack([known, unknown / COUNT_STD_FLOOR])

    def score(self, windows: Windows) -> np.ndarray:
        return self.deviations(windows).max(axis=1)
