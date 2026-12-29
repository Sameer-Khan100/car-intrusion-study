"""Distance from usual, measured separately upwards and downwards.

Parts of the car fall silent in normal use, for example with the ignition off, but no ID
sends much faster than usual. One standard deviation for both directions is inflated by the
silent periods and hides an ID that suddenly sends twice as often.
"""

import numpy as np

from car_intrusion.core.config import USUAL_RANGE


class UsualRange:
    """Zero at the median, one at the edge of the usual range on either side."""

    def __init__(self, normal: np.ndarray, floor: np.ndarray | float) -> None:
        low, self.middle, high = np.percentile(
            normal, [USUAL_RANGE[0], 50, USUAL_RANGE[1]], axis=0
        ).astype(np.float32)
        self.down = np.maximum(self.middle - low, floor)
        self.up = np.maximum(high - self.middle, floor)

    def scale(self, values: np.ndarray) -> np.ndarray:
        offset = values - self.middle
        return np.where(offset > 0, offset / self.up, offset / self.down).astype(np.float32)
