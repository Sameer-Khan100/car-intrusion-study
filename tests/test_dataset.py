import numpy as np
import pytest

from car_intrusion.modules.dataset.labels import injected_messages, matches_pattern
from car_intrusion.modules.dataset.parser import parse_bytes
from car_intrusion.modules.dataset.repository import to_recording
from car_intrusion.modules.dataset.schemas import Messages

LOG = (
    b"(1050000000.000000) can0 FFF#0000000000000000\n"
    b"(1050000000.001023) can0 0D0#5003FC00F8000044\n"
    b"(1050000001.500000) can0 655#00000000000000FF\n"
)


def test_parse_fixed_width():
    messages = parse_bytes(LOG)
    assert messages.can_id.tolist() == [0xFFF, 0x0D0, 0x655]
    assert messages.time.tolist() == pytest.approx([0, 0.001023, 1.5])
    assert messages.data[1].tolist() == [0x50, 0x03, 0xFC, 0, 0xF8, 0, 0, 0x44]


def test_both_parsers_agree_and_short_payloads_are_padded():
    messages = parse_bytes(LOG + b"(1050000002.000000) can0 123#AB\n")
    fixed = parse_bytes(LOG)
    assert (messages.data[:3] == fixed.data).all()
    assert (messages.can_id[:3] == fixed.can_id).all()
    assert messages.time[:3].tolist() == fixed.time.tolist()
    assert messages.data[3].tolist() == [0xAB, 0, 0, 0, 0, 0, 0, 0]


def test_bad_digit_is_rejected():
    with pytest.raises(ValueError):
        parse_bytes(LOG.replace(b"0D0#", b"0G0#"))


def entry(**changes):
    base = {
        "elapsed_sec": 10.0,
        "on_dyno": True,
        "injection_id": "0xd0",
        "injection_data_str": "XXXX04XXXXXXXXXX",
        "injection_interval": [1.0, 2.0],
    }
    return base | changes


def test_groups_and_attack_names():
    masquerade = to_recording("reverse_light_off_attack_1_masquerade", entry())
    assert (masquerade.group, masquerade.attack) == ("masquerade", "reverse_light_off")
    assert masquerade.injection_id == 0xD0
    fuzzing = to_recording("fuzzing_attack_1", entry(injection_id="XXX"))
    assert (fuzzing.group, fuzzing.injection_id) == ("injected", None)
    empty = entry(injection_id=None, injection_data_str=None, injection_interval=None)
    accelerator = to_recording("accelerator_attack_drive_1", empty)
    assert (accelerator.group, accelerator.interval) == ("accelerator", None)


def test_pattern_wildcards():
    data = np.array([[1, 2, 4, 0, 0, 0, 0, 0], [1, 2, 5, 0, 0, 0, 0, 0]], dtype=np.uint8)
    assert matches_pattern(data, "XXXX04XXXXXXXXXX").tolist() == [True, False]


def test_labels_need_id_data_and_interval():
    data = np.zeros((4, 8), dtype=np.uint8)
    data[:, 2] = [4, 4, 5, 4]
    messages = Messages(
        np.array([0.5, 1.5, 1.6, 1.7]), np.array([0xD0, 0xD0, 0xD0, 0xD1], dtype=np.uint16), data
    )
    labels = injected_messages(messages, to_recording("reverse_light_off_attack_1", entry()))
    assert labels.tolist() == [False, True, False, False]
    empty = entry(injection_id=None, injection_data_str=None, injection_interval=None)
    accelerator = to_recording("accelerator_attack_drive_1", empty)
    assert not injected_messages(messages, accelerator).any()
