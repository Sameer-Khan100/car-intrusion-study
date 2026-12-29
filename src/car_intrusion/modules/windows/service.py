"""Cut a recording into fixed time windows and describe each ID in each window."""

import numpy as np

from car_intrusion.core.config import WINDOW_SECONDS
from car_intrusion.modules.dataset.schemas import Messages
from car_intrusion.modules.windows.schemas import (
    CHANGE_RATE,
    CHANGE_SIZE,
    COUNT,
    FEATURES_PER_ID,
    GAP_MEAN,
    GAP_STD,
    Windows,
)


def build_windows(name: str, messages: Messages, injected: np.ndarray) -> Windows:
    """The last, incomplete window is dropped because its counts would be too low.

    Gaps and byte changes compare a message with the previous one of the same ID and belong
    to the window of the later message.
    """
    ids, id_index = np.unique(messages.can_id, return_inverse=True)
    total = int(messages.time[-1] // WINDOW_SECONDS)
    window = (messages.time // WINDOW_SECONDS).astype(np.int64)
    kept = window < total
    shape = (total, len(ids))
    size = total * len(ids)
    cell = window * len(ids) + id_index

    count = np.bincount(cell[kept], minlength=size)

    order = np.argsort(id_index, kind="stable")
    later, earlier = order[1:], order[:-1]
    pair = (id_index[later] == id_index[earlier]) & kept[later]
    later, earlier = later[pair], earlier[pair]
    pair_cell = cell[later]
    pairs = np.maximum(np.bincount(pair_cell, minlength=size), 1)

    def mean(values: np.ndarray) -> np.ndarray:
        return np.bincount(pair_cell, weights=values, minlength=size) / pairs

    gap = np.minimum(messages.time[later] - messages.time[earlier], WINDOW_SECONDS)
    gap_mean = mean(gap)
    gap_std = np.sqrt(np.maximum(mean(gap**2) - gap_mean**2, 0))
    # An ID that stays silent is as late as a window can show.
    gap_mean[count == 0] = WINDOW_SECONDS

    features = np.zeros((*shape, FEATURES_PER_ID), dtype=np.float32)
    features[:, :, COUNT] = count.reshape(shape)
    features[:, :, GAP_MEAN] = gap_mean.reshape(shape)
    features[:, :, GAP_STD] = gap_std.reshape(shape)
    for byte in range(8):
        column = messages.data[:, byte].astype(np.int16)
        step = np.abs(column[later] - column[earlier])
        features[:, :, CHANGE_RATE.start + byte] = mean(step > 0).reshape(shape)
        features[:, :, CHANGE_SIZE.start + byte] = mean(step / 255).reshape(shape)

    attacked = np.bincount(window[kept & injected], minlength=total) > 0
    return Windows(name, ids, features, attacked)


def align_ids(windows: Windows, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Features for a fixed list of IDs, and the number of messages from any other ID."""
    aligned = np.zeros((len(windows), len(ids), FEATURES_PER_ID), dtype=np.float32)
    aligned[:, :, GAP_MEAN] = WINDOW_SECONDS
    known = np.isin(windows.ids, ids)
    aligned[:, np.searchsorted(ids, windows.ids[known])] = windows.features[:, known]
    return aligned, windows.features[:, ~known, COUNT].sum(axis=1)
