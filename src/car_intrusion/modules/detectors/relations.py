"""Check 2: flag an ID whose bytes disagree with what all other IDs say."""

import numpy as np

from car_intrusion.core.config import BYTE_STD_FLOOR, RESIDUAL_FLOOR, RIDGE, Z_CLIP
from car_intrusion.modules.windows.values import Values


class Relations:
    """Predict the bytes of each ID from the bytes of all other IDs with ridge regression.

    With P the inverse of the regularised covariance, the prediction error of the block of
    bytes i is inv(P[i, i]) @ P[i] @ x, so one inverse serves every ID. The score is the
    largest error of any byte, relative to the largest error that byte reaches on normal
    recordings left out of the fit. Bytes that differ from drive to drive get a high limit.
    """

    def fit(self, normal: list[Values]) -> None:
        limits = []
        for held in normal:
            self._fit_weights([v for v in normal if v is not held])
            known = np.full((1 << 12, 8), RESIDUAL_FLOOR)
            known[self.ids] = self._raw_errors(held).max(axis=0).reshape(-1, 8)
            limits.append(known)
        self._fit_weights(normal)
        limit = np.maximum(np.max(limits, axis=0), RESIDUAL_FLOOR)
        self.limit = limit[self.ids].reshape(-1)

    def _fit_weights(self, normal: list[Values]) -> None:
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

    def errors(self, values: Values) -> np.ndarray:
        """Per window, ID and byte."""
        return (self._raw_errors(values) / self.limit).reshape(len(values), -1, 8)

    def _raw_errors(self, values: Values) -> np.ndarray:
        inputs = self._scale(self._fill(self._align(values)))
        return np.abs(inputs @ self.weights.T)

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
