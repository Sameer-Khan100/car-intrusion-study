"""Commands: download, prepare, run, report, followup."""

import argparse
import time

from car_intrusion.core.config import RESULTS_DIR


def prepare() -> None:
    """Parse the logs once and store their windows."""
    import pandas as pd

    from car_intrusion.modules.dataset.repository import extract, load_recordings
    from car_intrusion.modules.windows.repository import prepare as prepare_one

    extract()
    rows = [prepare_one(recording) for recording in load_recordings()]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "dataset.csv", index=False)
    print(table.to_string(index=False))


def run() -> None:
    """Train and score every fold, then write one row per fold and recording."""
    from car_intrusion.core.environment import write_environment
    from car_intrusion.modules.dataset.repository import load_recordings
    from car_intrusion.modules.detectors.autoencoder import Autoencoder, pick_device
    from car_intrusion.modules.detectors.timing import TimingRule
    from car_intrusion.modules.evaluation.service import evaluate, score_folds
    from car_intrusion.modules.reporting.explain import explain_attacks, normal_score_levels
    from car_intrusion.modules.reporting.pairs import check_pairs
    from car_intrusion.modules.windows.repository import load_windows

    started = time.time()
    write_environment(pick_device())
    recordings = load_recordings()
    windows = {r.name: load_windows(r) for r in recordings}
    print(f"{check_pairs(recordings)} pairs agree with the metadata")
    detectors = {"timing": TimingRule, "autoencoder": Autoencoder}
    scores = score_folds(recordings, windows, detectors)
    false_alarms, detections = evaluate(
        recordings, windows, scores, {"combined": ("timing", "autoencoder")}
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    false_alarms.to_csv(RESULTS_DIR / "folds_false_alarms.csv", index=False)
    detections.to_csv(RESULTS_DIR / "folds_detections.csv", index=False, float_format="%.6g")
    levels = normal_score_levels(scores)
    levels.to_csv(RESULTS_DIR / "normal_scores.csv", index=False, float_format="%.4f")
    explained = explain_attacks(recordings, windows)
    explained.to_csv(RESULTS_DIR / "explanations.csv", index=False, float_format="%.4f")
    print(f"finished in {time.time() - started:.0f}s")


def report() -> None:
    from car_intrusion.modules.reporting.service import write_report_files

    write_report_files()


def followup() -> None:
    """Score the two value checks in the same rotations and with the same budgets."""
    from car_intrusion.modules.dataset.repository import load_messages, load_recordings
    from car_intrusion.modules.detectors.novelty import NeverSeen
    from car_intrusion.modules.detectors.relations import Relations
    from car_intrusion.modules.detectors.timing import TimingRule
    from car_intrusion.modules.evaluation.service import evaluate, score_folds
    from car_intrusion.modules.reporting.followup import relation_levels, write_followup
    from car_intrusion.modules.windows.repository import load_windows
    from car_intrusion.modules.windows.values import build_values, load_values, save_values

    started = time.time()
    recordings = load_recordings()
    for recording in recordings:
        save_values(build_values(recording.name, load_messages(recording)))
    print(f"values prepared in {time.time() - started:.0f}s", flush=True)
    windows = {r.name: load_windows(r) for r in recordings}
    values = {r.name: load_values(r) for r in recordings}
    scores = score_folds(recordings, windows, {"timing": TimingRule})
    checks = {"never_seen": NeverSeen, "relations": Relations}
    scores |= score_folds(recordings, values, checks)
    combinations = {
        "value_checks": ("never_seen", "relations"),
        "timing_and_values": ("timing", "never_seen", "relations"),
    }
    write_followup(*evaluate(recordings, windows, scores, combinations))
    relation_levels(recordings, windows, values, scores)
    print(f"finished in {time.time() - started:.0f}s")


def main() -> None:
    from car_intrusion.modules.dataset.repository import download

    commands = {
        "download": download,
        "prepare": prepare,
        "run": run,
        "report": report,
        "followup": followup,
    }
    parser = argparse.ArgumentParser(prog="car_intrusion", description=__doc__)
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args().command]()
