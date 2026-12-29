import pandas as pd
import pytest

from car_intrusion.modules.reporting.pairs import count_pairs, pair_recordings
from car_intrusion.modules.reporting.uncertainty import (
    caught_intervals,
    compare_methods,
    exact_mcnemar,
    false_alarm_spread,
    wilson,
)


def table(rows):
    columns = ["method", "group", "attack", "recording", "caught", "delay"]
    return pd.DataFrame(rows, columns=columns).assign(budget=1)


def test_wilson_and_mcnemar():
    assert wilson(5, 10) == (pytest.approx(0.2366, abs=1e-3), pytest.approx(0.7634, abs=1e-3))
    assert exact_mcnemar(0, 0) == 1
    assert exact_mcnemar(10, 0) == pytest.approx(2 / 1024)
    assert exact_mcnemar(3, 3) == 1


def test_recordings_are_the_unit():
    rows = [("m", "g", "a", "r1", 1.0, 1), ("m", "g", "a", "r2", 0.4, 1)]
    rows += [("n", "g", "a", "r1", 0.0, 1), ("n", "g", "a", "r2", 0.5, 1)]
    intervals = caught_intervals(table(rows))
    assert intervals[["caught", "recordings"]].to_numpy().tolist() == [[1, 2], [1, 2]]
    row = compare_methods(table(rows)).iloc[0]
    assert (row["only_first"], row["only_second"], row["p"]) == (1, 1, 1)


def test_pairs_match_by_name():
    rows = [
        ("m", "injected", "a", "a_attack_1", 1.0, 0.5),
        ("m", "masquerade", "a", "a_attack_1_masquerade", 0.0, None),
        ("m", "injected", "fuzzing", "fuzzing_attack_1", 1.0, 0.5),
    ]
    pairs = pair_recordings(table(rows))
    assert pairs["pair"].tolist() == ["a_attack_1"]
    counts = count_pairs(pairs).iloc[0]
    assert (counts["pairs"], counts["lost"], counts["gained"]) == (1, 1, 0)


def test_false_alarm_spread_names_the_worst_recording():
    rows = [("m", 1, "a", 0, 1.0), ("m", 1, "b", 6, 2.0)]
    folds = pd.DataFrame(rows, columns=["method", "budget", "fold", "false_alarms", "hours"])
    row = false_alarm_spread(folds).iloc[0]
    assert (row["false_alarms_per_hour"], row["low"], row["high"]) == (2, 0, 3)
    assert (row["recordings_without"], row["highest_recording"]) == (1, "b")
