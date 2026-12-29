"""Record what the results were produced with."""

import platform
from importlib.metadata import version

from car_intrusion.core.config import (
    BATCH_SIZE,
    CODE_SIZE,
    EPOCHS,
    HIDDEN_SIZE,
    LEARNING_RATE,
    RESULTS_DIR,
    SEED,
    WINDOW_SECONDS,
)

_PACKAGES = ("torch", "numpy", "pandas", "matplotlib")


def write_environment(device: str) -> None:
    lines = [
        f"python {platform.python_version()} on {platform.system()} {platform.machine()}",
        f"device {device}, seed {SEED}, window {WINDOW_SECONDS} s",
        f"autoencoder hidden {HIDDEN_SIZE}, code {CODE_SIZE}, epochs {EPOCHS}, "
        f"batch size {BATCH_SIZE}, learning rate {LEARNING_RATE}",
        "",
        *(f"{name}=={version(name)}" for name in _PACKAGES),
    ]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "env.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
