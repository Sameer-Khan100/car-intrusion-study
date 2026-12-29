"""Derive message labels. ROAD labels recordings, not single messages."""

import numpy as np

from car_intrusion.modules.dataset.schemas import Messages, Recording


def injected_messages(messages: Messages, recording: Recording) -> np.ndarray:
    """True for messages inside the interval that match the injected ID and data.

    A real message that happens to carry the injected data is also marked. For the
    accelerator recordings nothing is injected, so nothing is marked.
    """
    if recording.interval is None:
        return np.zeros(len(messages), dtype=bool)
    start, end = recording.interval
    mask = (messages.time >= start) & (messages.time <= end)
    if recording.injection_id is not None:
        mask &= messages.can_id == recording.injection_id
    return mask & matches_pattern(messages.data, recording.injection_data or "X" * 16)


def matches_pattern(data: np.ndarray, pattern: str) -> np.ndarray:
    """Compare data bytes with a hex pattern in which XX leaves a byte open."""
    match = np.ones(len(data), dtype=bool)
    for i in range(8):
        digits = pattern[2 * i : 2 * i + 2].upper()
        if digits != "XX":
            match &= data[:, i] == int(digits, 16)
    return match
