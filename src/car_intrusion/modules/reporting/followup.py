"""Tables of the follow-up experiment."""

import pandas as pd

from car_intrusion.core.config import BUDGETS, FOLLOWUP_DIR, WINDOW_SECONDS
from car_intrusion.modules.reporting.tables import by_recording, summarise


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
