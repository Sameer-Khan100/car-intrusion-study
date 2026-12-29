"""Run every fold: train, choose thresholds, count false alarms, score the attacks.

For the fold that holds out normal recording R:
  1. the detectors are trained on all other normal recordings,
  2. the thresholds come from the other recordings, each scored by the fold that held it out,
  3. false alarms are counted on R, which took part in neither step,
  4. the same detectors and thresholds are applied to every attack recording.
"""

import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from car_intrusion.core.config import BUDGETS, CURVE_BUDGETS, WINDOW_SECONDS
from car_intrusion.modules.dataset.schemas import NORMAL, Recording
from car_intrusion.modules.detectors.base import Detector
from car_intrusion.modules.evaluation.metrics import chance_of_catching, detect
from car_intrusion.modules.evaluation.splits import leave_one_recording_out
from car_intrusion.modules.evaluation.thresholds import (
    allowed_alarms,
    joint_thresholds,
    threshold_for,
)
from car_intrusion.modules.windows.schemas import Windows

Scores = dict[tuple[str, str, str], np.ndarray]  # (fold, method, recording) -> window scores


def score_folds(
    recordings: list[Recording],
    windows: dict[str, Windows],
    detectors: dict[str, Callable[[], Detector]],
) -> Scores:
    scores: Scores = {}
    attacks = [r.name for r in recordings if r.group != NORMAL]
    for fold in leave_one_recording_out(recordings):
        started = time.time()
        for method, make in detectors.items():
            detector = make()
            detector.fit([windows[r.name] for r in fold.train])
            for name in (fold.held_out.name, *attacks):
                scores[fold.held_out.name, method, name] = detector.score(windows[name])
        print(f"held out {fold.held_out.name}: {time.time() - started:.1f}s", flush=True)
    return scores


def evaluate(
    recordings: list[Recording],
    windows: dict[str, Windows],
    scores: Scores,
    combinations: dict[str, tuple[str, ...]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per fold, method and budget for false alarms, and one per attack recording."""
    normal = [r.name for r in recordings if r.group == NORMAL]
    attacks = [r for r in recordings if r.group != NORMAL]
    single = list(dict.fromkeys(method for _, method, _ in scores))
    combinations = combinations or {}
    methods = [*single, *combinations]
    false_alarms, detections = [], []
    for held in normal:
        others = [name for name in normal if name != held]
        calibration = {
            m: np.concatenate([scores[name, m, name] for name in others]) for m in single
        }
        seconds = len(calibration[single[0]]) * WINDOW_SECONDS
        for budget in sorted({*BUDGETS, *CURVE_BUDGETS}):
            allowed = allowed_alarms(budget, seconds)
            for method in methods:
                if method in combinations:
                    parts = combinations[method]
                    joint = joint_thresholds(*(calibration[m] for m in parts), allowed=allowed)
                    limits = dict(zip(parts, joint, strict=True))
                else:
                    limits = {method: threshold_for(calibration[method], allowed)}

                def alarm(name: str, fold: str = held, limits: dict = limits) -> np.ndarray:
                    return np.any([scores[fold, m, name] > t for m, t in limits.items()], axis=0)

                key = {"fold": held, "method": method, "budget": budget}
                held_alarm = alarm(held)
                false_alarms.append(
                    key | {"windows": len(held_alarm), "false_alarms": int(held_alarm.sum())}
                )
                for recording in attacks:
                    found = detect(recording, windows[recording.name], alarm(recording.name))
                    detections.append(
                        key
                        | {
                            "recording": recording.name,
                            "group": recording.group,
                            "attack": recording.attack,
                            "chance": chance_of_catching(budget, found.attacked_windows),
                        }
                        | vars(found)
                    )
    return pd.DataFrame(false_alarms), pd.DataFrame(detections)
