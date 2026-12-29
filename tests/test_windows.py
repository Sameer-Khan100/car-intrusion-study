import numpy as np
import pytest

from car_intrusion.modules.dataset.schemas import Messages, Recording
from car_intrusion.modules.evaluation.splits import leave_one_recording_out
from car_intrusion.modules.windows.schemas import CHANGE_RATE, CHANGE_SIZE, COUNT, GAP_MEAN, GAP_STD
from car_intrusion.modules.windows.service import align_ids, build_windows


def make_windows():
    # ID 1 at 0.0, 0.5, 1.0, 1.5, 2.0 and ID 2 only once at 0.2.
    time = np.array([0.0, 0.2, 0.5, 1.0, 1.5, 2.0])
    can_id = np.array([1, 2, 1, 1, 1, 1], dtype=np.uint16)
    data = np.zeros((6, 8), dtype=np.uint8)
    data[:, 3] = [0, 9, 255, 255, 0, 0]
    injected = np.array([False, False, False, True, False, True])
    return build_windows("r", Messages(time, can_id, data), injected)


def test_counts_gaps_and_byte_changes():
    windows = make_windows()
    first_id = windows.features[:, 0]
    assert windows.features.shape == (2, 2, 19)  # the message at 2.0 opens a partial window
    assert first_id[:, COUNT].tolist() == [2, 2]
    assert first_id[:, GAP_MEAN].tolist() == [0.5, 0.5]
    assert first_id[:, GAP_STD].tolist() == [0, 0]
    assert first_id[:, CHANGE_RATE.start + 3].tolist() == [1, 0.5]
    assert first_id[:, CHANGE_SIZE.start + 3].tolist() == [1, 0.5]


def test_silent_id_and_attack_label():
    windows = make_windows()
    assert windows.features[1, 1, COUNT] == 0
    assert windows.features[1, 1, GAP_MEAN] == 1
    assert windows.attacked.tolist() == [False, True]


def test_align_moves_known_ids_and_counts_unknown_messages():
    aligned, unknown = align_ids(make_windows(), np.array([1, 7], dtype=np.uint16))
    assert aligned[:, 0, COUNT].tolist() == [2, 2]
    assert aligned[:, 1, COUNT].tolist() == [0, 0]
    assert aligned[0, 1, GAP_MEAN] == pytest.approx(1)
    assert unknown.tolist() == [1, 0]


def test_folds_split_by_recording_and_exclude_attacks():
    names = [("a", "normal"), ("b", "normal"), ("c", "normal"), ("x", "injected")]
    folds = leave_one_recording_out([Recording(n, g, "", 1.0, True) for n, g in names])
    assert [f.held_out.name for f in folds] == ["a", "b", "c"]
    for fold in folds:
        train = {r.name for r in fold.train}
        assert fold.held_out.name not in train
        assert len(train) == 2 and "x" not in train
