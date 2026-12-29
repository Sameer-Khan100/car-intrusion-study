"""Check 1: flag byte values that never occurred in normal driving."""

import numpy as np

from car_intrusion.modules.windows.values import Values

_SYMBOLS = 1 << 23
_PLACES = 1 << 15  # CAN ID and byte position


class NeverSeen:
    """Score of a window: most messages with a never-seen value in one byte of one ID.

    Some bytes, such as slow counters, take new values on every drive. To find them, each
    training recording is compared with the other training recordings. A byte that was new
    there needs more messages to stand out.
    """

    def fit(self, normal: list[Values]) -> None:
        drives = np.zeros(_SYMBOLS, dtype=np.int16)
        for item in normal:
            drives[np.unique(item.symbol)] += 1
        self.seen = drives > 0
        self.usual = np.zeros(_PLACES)
        for item in normal:
            _, place, total = self._new(item, drives > 1)  # new to every other recording
            np.maximum.at(self.usual, place, total)

    def score(self, values: Values) -> np.ndarray:
        window, place, total = self._new(values, self.seen)
        score = np.zeros(len(values))
        np.maximum.at(score, window, total / (1 + self.usual[place]))
        return score

    @staticmethod
    def _new(values: Values, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Messages with a new value, per window and byte position."""
        new = ~seen[values.symbol]
        key = values.window[new].astype(np.int64) * _PLACES + (values.symbol[new] >> 8)
        keys, inverse = np.unique(key, return_inverse=True)
        total = np.bincount(inverse, weights=values.count[new], minlength=len(keys))
        return keys // _PLACES, keys % _PLACES, total
