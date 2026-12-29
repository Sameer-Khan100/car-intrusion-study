"""Splits by whole recording. Rows of one recording never end up on both sides."""

from dataclasses import dataclass

from car_intrusion.modules.dataset.schemas import NORMAL, Recording


@dataclass(frozen=True)
class Fold:
    held_out: Recording
    train: tuple[Recording, ...]


def leave_one_recording_out(recordings: list[Recording]) -> list[Fold]:
    """One fold per normal recording. Attack recordings are never part of a fold."""
    normal = [r for r in recordings if r.group == NORMAL]
    return [Fold(held, tuple(r for r in normal if r is not held)) for held in normal]
