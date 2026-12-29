"""Summary tables. False alarms per hour stand next to every detection number."""

import pandas as pd

from car_intrusion.core.config import WINDOW_SECONDS

_KEY = ["method", "budget"]


def false_alarm_rates(false_alarms: pd.DataFrame) -> pd.DataFrame:
    """Measured on held-out normal recordings, pooled over the folds."""
    table = false_alarms.groupby(_KEY, sort=False)[["false_alarms", "windows"]].sum()
    table["hours"] = table["windows"] * WINDOW_SECONDS / 3600
    table["false_alarms_per_hour"] = table["false_alarms"] / table["hours"]
    return table.drop(columns="windows").reset_index()


def by_recording(detections: pd.DataFrame) -> pd.DataFrame:
    """Share of folds in which each recording was caught, and the median delay when caught."""
    keys = [*_KEY, "group", "attack", "recording"]
    grouped = detections.groupby(keys, sort=False)
    table = grouped.agg(
        folds=("caught", "size"),
        caught=("caught", "mean"),
        delay=("delay", "median"),
        attacked_windows=("attacked_windows", "first"),
        flagged_share=("flagged_windows", "mean"),
        chance=("chance", "first"),
    ).reset_index()
    table["flagged_share"] /= table["attacked_windows"]
    return table


def summarise(
    detections: pd.DataFrame, false_alarms: pd.DataFrame, by: tuple[str, ...] = ("group",)
) -> pd.DataFrame:
    """Share of attack recordings caught, averaged over folds, with the range over folds."""
    keys = [*_KEY, *by]
    per_fold = detections.groupby([*keys, "fold"], sort=False)["caught"].mean()
    levels = list(range(len(keys)))
    table = per_fold.groupby(level=levels, sort=False).agg(
        caught="mean", caught_min="min", caught_max="max"
    )
    grouped = detections.groupby(keys, sort=False)
    table["chance"] = grouped["chance"].mean()
    table["median_delay"] = grouped["delay"].median()
    table["recordings"] = grouped["recording"].nunique()
    rates = false_alarm_rates(false_alarms)[[*_KEY, "false_alarms_per_hour"]]
    table = table.reset_index().merge(rates, on=_KEY, how="left")
    front = [*keys, "false_alarms_per_hour", "recordings"]
    return table[[*front, *(c for c in table if c not in front)]]


def clean_part_rates(detections: pd.DataFrame) -> pd.DataFrame:
    """False alarms in the attack recordings before and after the injection."""
    rows = detections[detections["group"] == "injected"]
    table = rows.groupby(_KEY, sort=False)[["clean_alarms", "clean_windows"]].sum()
    hours = table["clean_windows"] * WINDOW_SECONDS / 3600
    table["false_alarms_per_hour"] = table["clean_alarms"] / hours
    return table.reset_index()
