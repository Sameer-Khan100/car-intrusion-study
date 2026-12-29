"""Check 2: flag an ID whose bytes disagree with what all other IDs say."""

import numpy as np

from car_intrusion.core.config import BYTE_STD_FLOOR, RESIDUAL_FLOOR, RIDGE, Z_CLIP
from car_intrusion.modules.windows.values import Values


class Relations:
    """Predict the bytes of each ID from the bytes of all other IDs with ridge regression.

    With P the inverse of the regularised covariance, the prediction error of the block of
    bytes i is inv(P[i, i]) @ P[i] @ x, so one inverse serves every ID. The score is the
    largest error of any byte, relative to the 99th percentile of its error in training.
    """

    def fit(self, normal: list[Values]) -> None:
        self.ids = np.unique(np.concatenate([v.ids for v in normal]))
        raw = [self._align(v) for v in normal]
        self.usual = np.nan_to_num(np.nanmedian(np.concatenate(raw), axis=0))
        rows = np.concatenate([self._fill(r) for r in raw])
        self.mean = rows.mean(axis=0)
        self.std = np.maximum(rows.std(axis=0), BYTE_STD_FLOOR)
        inputs = self._scale(rows)
        covariance = inputs.T @ inputs / len(inputs) + RIDGE * np.eye(inputs.shape[1])
        precision = np.linalg.inv(covariance)
        self.weights = np.zeros_like(precision)
        for start in range(0, len(precision), 8):
            block = slice(start, start + 8)
            self.weights[block] = np.linalg.solve(precision[block, block], precision[block])
        errors = np.abs(inputs @ self.weights.T)
        self.limit = np.maximum(np.percentile(errors, 99, axis=0), RESIDUAL_FLOOR)

    def errors(self, values: Values) -> np.ndarray:
        """Per window, ID and byte."""
        inputs = self._scale(self._fill(self._align(values)))
        return (np.abs(inputs @ self.weights.T) / self.limit).reshape(len(values), -1, 8)

    def score(self, values: Values) -> np.ndarray:
        return self.errors(values).max(axis=(1, 2))

    def _align(self, values: Values) -> np.ndarray:
        aligned = np.full((len(values), len(self.ids), 8), np.nan)
        known = np.isin(values.ids, self.ids)
        aligned[:, np.searchsorted(self.ids, values.ids[known])] = values.means[:, known]
        return aligned.reshape(len(values), -1)

    def _fill(self, rows: np.ndarray) -> np.ndarray:
        """A silent ID keeps its last value. Before its first message it gets the usual one."""
        steps = np.arange(len(rows))[:, None]
        last = np.maximum.accumulate(np.where(np.isnan(rows), -1, steps), axis=0)
        filled = np.take_along_axis(rows, np.maximum(last, 0), axis=0)
        return np.where(last < 0, self.usual, filled)

    def _scale(self, rows: np.ndarray) -> np.ndarray:
        return np.clip((rows - self.mean) / self.std, -Z_CLIP, Z_CLIP)
