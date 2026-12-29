import math

import numpy as np
import pandas as pd
import pytest

from car_intrusion.modules.dataset.schemas import Recording
from car_intrusion.modules.evaluation.metrics import chance_of_catching, detect
from car_intrusion.modules.evaluation.service import evaluate
from car_intrusion.modules.evaluation.thresholds import (
    allowed_alarms,
    joint_thresholds,
    threshold_for,
)
from car_intrusion.modules.reporting.tables import false_alarm_rates, summarise
from car_intrusion.modules.windows.schemas import Windows


def make(name, size, attacked=()):
    mask = np.zeros(size, dtype=bool)
    mask[list(attacked)] = True
    return Windows(name, np.array([1]), np.zeros((size, 1, 19), dtype=np.float32), mask)


def test_budget_is_rounded_down():
    assert allowed_alarms(1, 3 * 3600) == 3
    assert allowed_alarms(1, 2.99 * 3600) == 2
    assert allowed_alarms(1, 1800) == 0


def test_threshold_allows_exactly_the_budget():
    scores = np.array([1.0, 5.0, 3.0, 4.0, 2.0])
    for allowed in range(5):
        assert (scores > threshold_for(scores, allowed)).sum() == allowed
    ties = np.array([1.0, 9.0, 9.0, 9.0])
    assert (ties > threshold_for(ties, 2)).sum() == 0


def test_joint_thresholds_share_one_budget():
    generator = np.random.default_rng(0)
    first, second = generator.random(1000), generator.random(1000)
    for allowed in (0, 1, 5, 20):
        a, b = joint_thresholds(first, second, allowed=allowed)
        assert ((first > a) | (second > b)).sum() <= allowed
    a, b = joint_thresholds(first, first, allowed=20)  # full overlap costs nothing extra
    assert (first > a).sum() == 20


def test_detection_ignores_alarms_before_the_attack():
    recording = Recording("x", "injected", "fuzzing", 6.0, True, interval=(2.5, 4.5))
    windows = make("x", 6, attacked=(2, 3, 4))
    alarm = np.array([True, False, False, True, True, False])
    found = detect(recording, windows, alarm)
    assert (found.caught, found.delay, found.flagged_windows) == (True, 1.5, 2)
    assert (found.clean_windows, found.clean_alarms) == (3, 1)
    missed = detect(recording, windows, np.array([True] + [False] * 5))
    assert not missed.caught and math.isnan(missed.delay)


def test_accelerator_is_under_attack_throughout():
    recording = Recording("x", "accelerator", "accelerator", 3.0, True)
    found = detect(recording, make("x", 3), np.array([False, True, False]))
    assert (found.caught, found.delay, found.clean_windows) == (True, 2.0, 0)


def test_chance():
    assert chance_of_catching(3600, 1) == 1
    assert chance_of_catching(36, 2) == pytest.approx(1 - 0.99**2)


def test_threshold_never_sees_the_held_out_recording():
    size = 7200
    normal = [Recording(n, "normal", "", size, True) for n in "abc"]
    attack = Recording("x", "injected", "fuzzing", 10, True, interval=(5, 10))
    windows = {r.name: make(r.name, size) for r in normal}
    windows["x"] = make("x", 10, attacked=range(5, 10))
    ramp = np.linspace(0, 1, size)
    scores = {}
    for fold in "abc":
        # Recording c is unlike the others. Its own alarms must show up as false alarms.
        scores[fold, "m", fold] = ramp + (10 if fold == "c" else 0)
        scores[fold, "m", "x"] = np.full(10, 5.0)
    false_alarms, detections = evaluate([*normal, attack], windows, scores)
    at_one = false_alarms[false_alarms["budget"] == 1].set_index("fold")["false_alarms"]
    assert at_one["c"] == size
    assert at_one["a"] == 0
    caught = detections[detections["budget"] == 1].set_index("fold")["caught"]
    assert caught.to_dict() == {"a": False, "b": False, "c": True}


def test_summary_carries_the_false_alarm_rate():
    key = {"method": "m", "budget": 1}
    detections = pd.DataFrame(
        key | {"fold": f, "group": "g", "recording": r, "caught": c, "delay": 1.0, "chance": 0.1}
        for f, r, c in [("a", "x", True), ("a", "y", False), ("b", "x", True), ("b", "y", True)]
    )
    false_alarms = pd.DataFrame(
        key | {"fold": f, "windows": 1800, "false_alarms": n} for f, n in [("a", 2), ("b", 1)]
    )
    assert false_alarm_rates(false_alarms)["false_alarms_per_hour"].tolist() == [3]
    row = summarise(detections, false_alarms).iloc[0]
    assert (row["caught"], row["caught_min"], row["caught_max"]) == (0.75, 0.5, 1)
    assert row["false_alarms_per_hour"] == 3
