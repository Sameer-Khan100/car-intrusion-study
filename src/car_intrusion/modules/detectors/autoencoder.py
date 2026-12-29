"""Small autoencoder that learns to rebuild windows of normal driving."""

import numpy as np
import torch
from torch import nn

from car_intrusion.core.config import (
    BATCH_SIZE,
    CODE_SIZE,
    EPOCHS,
    HIDDEN_SIZE,
    LEARNING_RATE,
    SEED,
    Z_CLIP,
)
from car_intrusion.modules.windows.scaling import UsualRange
from car_intrusion.modules.windows.schemas import (
    CHANGE_RATE,
    CHANGE_SIZE,
    COUNT,
    FEATURES_PER_ID,
    GAP_MEAN,
    GAP_STD,
    Windows,
)
from car_intrusion.modules.windows.service import align_ids

# Smallest spread assumed per feature, so that a value that never moved in training
# does not turn a tiny change into a huge one.
_FLOOR = np.empty(FEATURES_PER_ID, dtype=np.float32)
_FLOOR[COUNT] = 1.0
_FLOOR[[GAP_MEAN, GAP_STD]] = 0.01
_FLOOR[CHANGE_RATE] = 0.05
_FLOOR[CHANGE_SIZE] = 0.01


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class Autoencoder:
    """Score of a window: the largest rebuilding error of any single ID.

    The maximum is used and not the mean over all IDs, because an attack on one ID would
    disappear among about a hundred others.
    """

    def __init__(self, epochs: int = EPOCHS, device: str | None = None) -> None:
        self.epochs = epochs
        self.device = device or pick_device()

    def fit(self, normal: list[Windows]) -> None:
        torch.manual_seed(SEED)
        self.ids = np.unique(np.concatenate([w.ids for w in normal]))
        features = np.concatenate([align_ids(w, self.ids)[0] for w in normal])
        self.usual = UsualRange(features, _FLOOR)
        inputs = self._scale(features)

        width = inputs.shape[1]
        self.model = nn.Sequential(
            nn.Linear(width, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, CODE_SIZE),
            nn.ReLU(),
            nn.Linear(CODE_SIZE, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, width),
        ).to(self.device)
        optimiser = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        shuffle = torch.Generator().manual_seed(SEED)
        self.losses = []
        for _ in range(self.epochs):
            total = torch.zeros((), device=self.device)
            for batch in torch.randperm(len(inputs), generator=shuffle).split(BATCH_SIZE):
                rows = inputs[batch.to(self.device)]
                loss = nn.functional.mse_loss(self.model(rows), rows)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                total += loss.detach() * len(rows)
            self.losses.append(total.item() / len(inputs))

    def errors(self, windows: Windows) -> np.ndarray:
        """Mean squared error per window and ID, with one extra column for unknown IDs."""
        _, unknown = align_ids(windows, self.ids)
        extra = np.minimum(unknown, Z_CLIP) ** 2
        return np.column_stack([self.squared_errors(windows).mean(axis=2), extra])

    def squared_errors(self, windows: Windows) -> np.ndarray:
        """Per window, known ID and feature."""
        inputs = self._scale(align_ids(windows, self.ids)[0])
        with torch.no_grad():
            squared = (self.model(inputs) - inputs) ** 2
        return squared.reshape(len(windows), len(self.ids), FEATURES_PER_ID).cpu().numpy()

    def score(self, windows: Windows) -> np.ndarray:
        return self.errors(windows).max(axis=1)

    def _scale(self, features: np.ndarray) -> torch.Tensor:
        scaled = np.clip(self.usual.scale(features), -Z_CLIP, Z_CLIP)
        return torch.from_numpy(scaled.reshape(len(scaled), -1)).to(self.device)
