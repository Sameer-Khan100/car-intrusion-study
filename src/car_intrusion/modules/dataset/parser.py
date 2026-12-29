"""Parse candump logs such as `(1050000000.001023) can0 107#0000000000000000`."""

from pathlib import Path

import numpy as np

from car_intrusion.modules.dataset.schemas import Messages

_WIDTH = 46  # length of a line with a three-digit ID and eight data bytes
_TEMPLATE = b"(0000000000.000000) can0 000#0000000000000000\n"
_SECONDS, _MICROS = slice(1, 11), slice(12, 18)
_ID, _DATA = slice(25, 28), slice(29, 45)
_PUNCTUATION = [i for i, c in enumerate(_TEMPLATE) if c != ord("0") or i == 23]

_HEX = np.full(256, 255, dtype=np.uint8)
for _digit in b"0123456789abcdefABCDEF":
    _HEX[_digit] = int(chr(_digit), 16)


def parse_log(path: Path) -> Messages:
    return parse_bytes(path.read_bytes())


def parse_bytes(raw: bytes) -> Messages:
    if raw and not raw.endswith(b"\n"):
        raw += b"\n"
    if len(raw) % _WIDTH == 0:
        rows = np.frombuffer(raw, dtype=np.uint8).reshape(-1, _WIDTH)
        expected = np.frombuffer(_TEMPLATE, dtype=np.uint8)[_PUNCTUATION]
        if (rows[:, _PUNCTUATION] == expected).all():
            return _parse_fixed_width(rows)
    return _parse_lines(raw)


def _parse_fixed_width(rows: np.ndarray) -> Messages:
    seconds = _decimal(rows[:, _SECONDS])
    micros = _decimal(rows[:, _MICROS])
    ids = _HEX[rows[:, _ID]].astype(np.uint16)
    nibbles = _HEX[rows[:, _DATA]]
    if (ids == 255).any() or (nibbles == 255).any():
        raise ValueError("log contains a digit that is not hexadecimal")
    can_id = (ids[:, 0] << 8) | (ids[:, 1] << 4) | ids[:, 2]
    data = (nibbles[:, 0::2] << 4) | nibbles[:, 1::2]
    return _messages(seconds * 1_000_000 + micros, can_id, data)


def _parse_lines(raw: bytes) -> Messages:
    """Slower path for logs with other line lengths. Short messages are padded with zeros."""
    stamps, ids, payloads = [], [], []
    for line in raw.decode("ascii").splitlines():
        if not line.strip():
            continue
        stamp, _, frame = line.split()
        can_id, payload = frame.split("#")
        seconds, micros = stamp.strip("()").split(".")
        stamps.append(int(seconds) * 1_000_000 + int(micros.ljust(6, "0")))
        ids.append(int(can_id, 16))
        payloads.append(bytes.fromhex(payload).ljust(8, b"\0"))
    data = np.frombuffer(b"".join(payloads), dtype=np.uint8).reshape(-1, 8)
    return _messages(np.array(stamps, dtype=np.int64), np.array(ids, dtype=np.uint16), data)


def _decimal(digits: np.ndarray) -> np.ndarray:
    powers = 10 ** np.arange(digits.shape[1] - 1, -1, -1, dtype=np.int64)
    return (digits - ord("0")).astype(np.int64) @ powers


def _messages(micros: np.ndarray, can_id: np.ndarray, data: np.ndarray) -> Messages:
    start = micros[0] if len(micros) else 0
    return Messages((micros - start) / 1e6, can_id, data)
