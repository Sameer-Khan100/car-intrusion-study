"""Which ID stands out in each attack recording, and how normal driving compares.

For explanation only. The detectors here are trained on all normal recordings, and nothing
from this file feeds back into thresholds or settings.
"""

import numpy as np
import pandas as pd

from car_intrusion.modules.dataset.schemas import NORMAL, Recording
from car_intrusion.modules.detectors.autoencoder import Autoencoder
from car_intrusion.modules.detectors.timing import TimingRule
from car_intrusion.modules.evaluation.metrics import attack_mask
from car_intrusion.modules.windows.schemas import COUNT, GAP_MEAN, GAP_STD, Windows
from car_intrusion.modules.windows.service import align_ids


def explain_attacks(recordings: list[Recording], windows: dict[str, Windows]) -> pd.DataFrame:
    normal = [windows[r.name] for r in recordings if r.group == NORMAL]
    timing, autoencoder = TimingRule(), Autoencoder()
    timing.fit(normal)
    autoencoder.fit(normal)
    rows = []
    for recording in recordings:
        if recording.group == NORMAL:
            continue
        item = windows[recording.name]
        mask = attack_mask(recording, item)
        deviations = timing.deviations(item)[mask]
        window, column = np.unravel_index(deviations.argmax(), deviations.shape)
        row = {
            "recording": recording.name,
            "group": recording.group,
            "injected_id": _hex(recording.injection_id),
            "timing_top_score": deviations.max(),
            "timing_top_id": "unknown IDs",
            "autoencoder_top_error": autoencoder.score(item)[mask].max(),
        }
        if column < len(timing.ids):
            counts = align_ids(item, timing.ids)[0][mask][:, column, COUNT]
            row["timing_top_id"] = _hex(timing.ids[column])
            row["messages_in_window"] = counts[window]
            row["usual_messages"] = timing.usual.middle[column]
        row |= _autoencoder_parts(autoencoder, item, mask)
        if recording.injection_id is not None:
            place = np.searchsorted(autoencoder.ids, recording.injection_id)
            row["autoencoder_error_on_injected_id"] = np.median(
                autoencoder.errors(item)[mask][:, place]
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _autoencoder_parts(autoencoder: Autoencoder, item: Windows, mask: np.ndarray) -> dict:
    """Which features make up the error behind the highest score under attack."""
    errors = autoencoder.errors(item)[mask]
    window, column = np.unravel_index(errors.argmax(), errors.shape)
    if column == len(autoencoder.ids):
        return {"autoencoder_top_id": "unknown IDs"}
    parts = autoencoder.squared_errors(item)[mask][window, column]
    total = parts.sum()
    gaps = parts[[GAP_MEAN, GAP_STD]].sum()
    return {
        "autoencoder_top_id": _hex(autoencoder.ids[column]),
        "share_counts": parts[COUNT] / total,
        "share_gaps": gaps / total,
        "share_bytes": (total - parts[COUNT] - gaps) / total,
    }


def _hex(can_id: int | None) -> str:
    return "" if can_id is None else f"0x{int(can_id):03X}"


def normal_score_levels(scores: dict[tuple[str, str, str], np.ndarray]) -> pd.DataFrame:
    """Scores of normal windows, each from the fold that held its recording out."""
    rows = []
    for method in dict.fromkeys(method for _, method, _ in scores):
        held = {fold: s for (fold, m, name), s in scores.items() if m == method and fold == name}
        for name, values in {"all": np.concatenate(list(held.values())), **held}.items():
            rows.append(
                {
                    "method": method,
                    "recording": name,
                    "median": np.median(values),
                    "p99": np.percentile(values, 99),
                    "max": values.max(),
                }
            )
    return pd.DataFrame(rows)
