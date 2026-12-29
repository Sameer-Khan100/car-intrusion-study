"""What the data bytes say in each window, and not only how they change."""

from dataclasses import dataclass

import numpy as np

from car_intrusion.core.config import VALUES_DIR, WINDOW_SECONDS
from car_intrusion.modules.dataset.schemas import Messages, Recording


@dataclass(frozen=True)
class Values:
    name: str
    size: int  # number of windows
    ids: np.ndarray  # sorted CAN IDs seen in the recording
    means: np.ndarray  # float32, (windows, ids, 8), byte mean from 0 to 1, NaN if silent
    window: np.ndarray  # the next three describe one byte value seen in one window
    symbol: np.ndarray  # (CAN ID << 11) | (byte position << 8) | byte value
    count: np.ndarray  # messages in that window that carry it

    def __len__(self) -> int:
        return self.size


def build_values(name: str, messages: Messages) -> Values:
    total = int(messages.time[-1] // WINDOW_SECONDS)
    window = (messages.time // WINDOW_SECONDS).astype(np.int64)
    kept = window < total
    window, data = window[kept], messages.data[kept]
    ids, index = np.unique(messages.can_id, return_inverse=True)
    index = index[kept]
    size = total * len(ids)
    cell = window * len(ids) + index
    messages_in_cell = np.bincount(cell, minlength=size)
    means = np.full((size, 8), np.nan, dtype=np.float32)
    windows, symbols, counts = [], [], []
    for byte in range(8):
        sums = np.bincount(cell, weights=data[:, byte], minlength=size)
        heard = messages_in_cell > 0
        means[heard, byte] = sums[heard] / messages_in_cell[heard] / 255
        keys, count = np.unique(cell * 256 + data[:, byte], return_counts=True)
        cells, value = keys // 256, keys % 256
        windows.append(cells // len(ids))
        symbols.append((ids[cells % len(ids)].astype(np.int64) << 11) | (byte << 8) | value)
        counts.append(count)
    return Values(
        name,
        total,
        ids,
        means.reshape(total, len(ids), 8),
        np.concatenate(windows).astype(np.int32),
        np.concatenate(symbols).astype(np.int32),
        np.concatenate(counts).astype(np.int32),
    )


def save_values(values: Values) -> None:
    VALUES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(VALUES_DIR / f"{values.name}.npz", **vars(values))


def load_values(recording: Recording) -> Values:
    with np.load(VALUES_DIR / f"{recording.name}.npz") as stored:
        fields = {key: stored[key] for key in stored.files}
    return Values(**fields | {"name": recording.name, "size": int(fields["size"])})
