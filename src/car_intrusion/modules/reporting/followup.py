"""Tables of the follow-up experiment."""

import numpy as np
import pandas as pd

from car_intrusion.core.config import BUDGETS, FOLLOWUP_DIR, WINDOW_SECONDS
from car_intrusion.modules.dataset.schemas import MASQUERADE, NORMAL, Recording
from car_intrusion.modules.detectors.relations import Relations
from car_intrusion.modules.reporting.tables import by_recording, summarise
from car_intrusion.modules.windows.schemas import Windows
from car_intrusion.modules.windows.values import Values


def write_followup(false_alarms: pd.DataFrame, detections: pd.DataFrame) -> None:
    curve = summarise(detections, false_alarms)
    per_fold = false_alarms.assign(hours=false_alarms["windows"] * WINDOW_SECONDS / 3600)
    tables = {
        "summary": curve,
        "by_attack": summarise(detections, false_alarms, ("group", "attack")),
        "by_recording": by_recording(detections),
        "false_alarms_by_recording": per_fold.drop(columns="windows"),
    }
    FOLLOWUP_DIR.mkdir(parents=True, exist_ok=True)
    curve.to_csv(FOLLOWUP_DIR / "curve.csv", index=False, float_format="%.4f")
    for name, table in tables.items():
        rows = table[table["budget"].isin(BUDGETS)]
        rows.to_csv(FOLLOWUP_DIR / f"{name}.csv", index=False, float_format="%.4f")


def relation_levels(
    recordings: list[Recording],
    windows: dict[str, Windows],
    values: dict[str, Values],
    scores: dict[tuple[str, str, str], np.ndarray],
) -> None:
    """Highest relation score inside and outside each masquerade, and on held-out normal driving.

    For explanation only: the attacks are scored here by a model of all normal recordings.
    """
    check = Relations()
    check.fit([values[r.name] for r in recordings if r.group == NORMAL])
    rows = []
    for recording in recordings:
        row = {"recording": recording.name, "group": recording.group}
        if recording.group == NORMAL:
            row["highest_outside"] = scores[recording.name, "relations", recording.name].max()
        elif recording.group == MASQUERADE:
            score, attacked = check.score(values[recording.name]), windows[recording.name].attacked
            row |= {
                "highest_inside": score[attacked].max(),
                "highest_outside": score[~attacked].max(),
            }
        else:
            continue
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(FOLLOWUP_DIR / "relation_levels.csv", index=False, float_format="%.4f")
