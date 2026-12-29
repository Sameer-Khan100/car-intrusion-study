"""Write every summary table and figure from the stored fold results."""

import pandas as pd

from car_intrusion.core.config import BUDGETS, RESULTS_DIR, WINDOW_SECONDS
from car_intrusion.modules.reporting.pairs import count_pairs, pair_recordings
from car_intrusion.modules.reporting.plots import plot_heatmap, plot_tradeoff
from car_intrusion.modules.reporting.tables import (
    by_recording,
    clean_part_rates,
    false_alarm_rates,
    summarise,
)
from car_intrusion.modules.reporting.uncertainty import (
    caught_intervals,
    compare_methods,
    false_alarm_spread,
)


def write_report_files() -> None:
    false_alarms = pd.read_csv(RESULTS_DIR / "folds_false_alarms.csv")
    detections = pd.read_csv(RESULTS_DIR / "folds_detections.csv")

    curve = summarise(detections, false_alarms)
    by_attack = summarise(detections, false_alarms, ("group", "attack"))
    per_fold = false_alarms[false_alarms["budget"].isin(BUDGETS)].copy()
    per_fold["hours"] = per_fold["windows"] * WINDOW_SECONDS / 3600
    recordings = _main_budgets(by_recording(detections))
    pairs = pair_recordings(recordings)
    tables = {
        "caught_intervals": caught_intervals(recordings),
        "method_comparisons": compare_methods(recordings),
        "false_alarm_spread": false_alarm_spread(per_fold),
        "pairs": pairs,
        "pair_counts": count_pairs(pairs),
        "summary": _main_budgets(curve),
        "curve": curve,
        "by_attack": _main_budgets(by_attack),
        "by_recording": recordings,
        "false_alarms": _main_budgets(false_alarm_rates(false_alarms)),
        "false_alarms_by_recording": per_fold.drop(columns="windows"),
        "false_alarms_in_attack_recordings": _main_budgets(clean_part_rates(detections)),
    }
    for name, table in tables.items():
        table.to_csv(RESULTS_DIR / f"{name}.csv", index=False, float_format="%.4f")
    plot_tradeoff(curve)
    plot_heatmap(by_attack)
    for name in ("summary", "caught_intervals", "pair_counts", "false_alarm_spread"):
        print(tables[name].round(3).to_string(index=False), end="\n\n")


def _main_budgets(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["budget"].isin(BUDGETS)]
