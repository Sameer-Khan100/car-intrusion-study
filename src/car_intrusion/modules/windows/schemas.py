"""Windowed form of one recording."""

from dataclasses import dataclass

import numpy as np

# Per ID and window: count, mean gap, gap spread, then for each of the eight data bytes
# how often it changed and how far it moved.
FEATURES_PER_ID = 3 + 8 + 8
COUNT, GAP_MEAN, GAP_STD = 0, 1, 2
CHANGE_RATE, CHANGE_SIZE = slice(3, 11), slice(11, 19)


@dataclass(frozen=True)
class Windows:
    name: str
    ids: np.ndarray  # sorted CAN IDs seen in the recording
    features: np.ndarray  # float32, shape (windows, ids, FEATURES_PER_ID)
    attacked: np.ndarray  # bool, window contains an injected message

    def __len__(self) -> int:
        return len(self.features)
