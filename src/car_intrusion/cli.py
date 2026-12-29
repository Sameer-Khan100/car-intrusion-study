"""Commands: download, prepare, run, report."""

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
    from car_intrusion.modules.windows.repository import load_windows

    started = time.time()
    write_environment(pick_device())
    recordings = load_recordings()
    windows = {r.name: load_windows(r) for r in recordings}
    detectors = {"timing": TimingRule, "autoencoder": Autoencoder}
    scores = score_folds(recordings, windows, detectors)
    false_alarms, detections = evaluate(recordings, windows, scores)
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


def main() -> None:
    from car_intrusion.modules.dataset.repository import download

    commands = {"download": download, "prepare": prepare, "run": run, "report": report}
    parser = argparse.ArgumentParser(prog="car_intrusion", description=__doc__)
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args().command]()
