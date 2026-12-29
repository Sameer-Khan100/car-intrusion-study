"""Records of the dataset."""

from dataclasses import dataclass

import numpy as np

NORMAL = "normal"
INJECTED = "injected"
MASQUERADE = "masquerade"
ACCELERATOR = "accelerator"


@dataclass(frozen=True)
class Messages:
    """Raw CAN messages of one recording, in order of arrival."""

    time: np.ndarray  # seconds since the first message, float64
    can_id: np.ndarray  # uint16
    data: np.ndarray  # uint8, shape (n, 8)

    def __len__(self) -> int:
        return len(self.time)


@dataclass(frozen=True)
class Recording:
    """Metadata of one recording."""

    name: str
    group: str  # normal, injected, masquerade or accelerator
    attack: str  # attack type, empty for normal driving
    seconds: float
    on_dyno: bool
    injection_id: int | None = None  # None for fuzzing, which uses every ID
    injection_data: str | None = None  # hex, X means that digit was left alone
    interval: tuple[float, float] | None = None
