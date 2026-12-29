"""Check 1: flag byte values that never occurred in normal driving."""

import numpy as np

from car_intrusion.modules.windows.values import Values


class NeverSeen:
    """Score of a window: most messages of one ID with a never-seen value in one byte.

    Counting messages separates a value that is held from one that appears for a moment.
    """

    def fit(self, normal: list[Values]) -> None:
        self.seen = np.zeros(1 << 23, dtype=bool)
        for item in normal:
            self.seen[item.symbol] = True

    def score(self, values: Values) -> np.ndarray:
        new = ~self.seen[values.symbol]
        place = (values.window[new].astype(np.int64) << 15) | (values.symbol[new] >> 8)
        places, inverse = np.unique(place, return_inverse=True)
        totals = np.bincount(inverse, weights=values.count[new], minlength=len(places))
        score = np.zeros(len(values))
        np.maximum.at(score, places >> 15, totals)
        return score
