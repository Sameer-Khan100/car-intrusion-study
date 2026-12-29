"""Interface shared by the detectors."""

from typing import Protocol

import numpy as np

from car_intrusion.modules.windows.schemas import Windows


class Detector(Protocol):
    def fit(self, normal: list[Windows]) -> None:
        """Learn from recordings of normal driving."""

    def score(self, windows: Windows) -> np.ndarray:
        """One number per window. Higher means less like normal driving."""
