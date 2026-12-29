import numpy as np
import pytest

from car_intrusion.modules.dataset.schemas import Messages
from car_intrusion.modules.detectors.novelty import NeverSeen
from car_intrusion.modules.detectors.relations import Relations
from car_intrusion.modules.windows.values import build_values


def drive(seconds=300, seed=0, forge=None):
    """IDs 1 and 2 carry the same speed, ten messages each per second."""
    generator = np.random.default_rng(seed)
    speed = np.repeat(generator.integers(0, 200, seconds + 1), 10)
    time = np.arange(len(speed)) / 10
    data = np.zeros((2 * len(speed), 8), dtype=np.uint8)
    data[0::2, 0] = speed
    data[1::2, 3] = speed
    if forge is not None:
        data[0::2, 0] = forge
    ids = np.tile(np.array([1, 2], dtype=np.uint16), len(speed))
    return build_values("d", Messages(np.repeat(time, 2), ids, data))


def test_means_and_counts():
    data = np.zeros((4, 8), dtype=np.uint8)
    data[:, 0] = [0, 255, 7, 9]
    messages = Messages(np.array([0, 0.5, 1.2, 2]), np.array([1, 1, 2, 1], dtype=np.uint16), data)
    values = build_values("d", messages)
    assert len(values) == 2
    assert values.means[0, 0, 0] == pytest.approx(0.5)
    assert np.isnan(values.means[1, 0]).all()
    assert values.count[(values.window == 1) & (values.symbol == ((2 << 11) | 7))].tolist() == [1]


def test_never_seen_counts_messages_with_new_values():
    check = NeverSeen()
    check.fit([drive(), drive()])
    assert check.score(drive()).max() == 0
    assert (check.score(drive(seconds=20, forge=255)) == 10).all()


def test_bytes_that_are_new_on_every_drive_are_trusted_less():
    check = NeverSeen()
    check.fit([drive(forge=210), drive(forge=220)])
    assert check.score(drive(seconds=20, forge=230)).max() < 1


def test_relations_flag_a_plausible_value_that_disagrees():
    check = Relations()
    check.fit([drive(), drive(seed=2)])
    honest = check.score(drive(seconds=50, seed=1))
    forged = check.score(drive(seconds=50, seed=1, forge=100))
    assert honest.max() < 2
    assert np.median(forged) > 5 * np.median(honest)
