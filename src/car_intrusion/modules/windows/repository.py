"""Store windows on disk so that the logs are parsed only once."""

import numpy as np

from car_intrusion.core.config import CACHE_DIR
from car_intrusion.modules.dataset.labels import injected_messages
from car_intrusion.modules.dataset.repository import load_messages
from car_intrusion.modules.dataset.schemas import Recording
from car_intrusion.modules.windows.schemas import Windows
from car_intrusion.modules.windows.service import build_windows


def prepare(recording: Recording) -> dict[str, object]:
    """Parse one log, save its windows and return one row for the dataset table."""
    messages = load_messages(recording)
    injected = injected_messages(messages, recording)
    windows = build_windows(recording.name, messages, injected)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE_DIR / f"{recording.name}.npz",
        ids=windows.ids,
        features=windows.features,
        attacked=windows.attacked,
    )
    return {
        "recording": recording.name,
        "group": recording.group,
        "attack": recording.attack,
        "on_dyno": recording.on_dyno,
        "seconds": recording.seconds,
        "messages": len(messages),
        "ids": len(windows.ids),
        "injected_messages": int(injected.sum()),
        "windows": len(windows),
        "attacked_windows": int(windows.attacked.sum()),
    }


def load_windows(recording: Recording) -> Windows:
    with np.load(CACHE_DIR / f"{recording.name}.npz") as stored:
        return Windows(recording.name, stored["ids"], stored["features"], stored["attacked"])
