"""Settings that define the study. Everything a reader may want to change is here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw"
ROAD_ZIP = RAW_DIR / "road.zip"
LOGS_DIR = RAW_DIR / "road"
CACHE_DIR = RAW_DIR / "windows"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

ROAD_URL = "https://zenodo.org/records/10462796/files/road.zip?download=1"
ROAD_MD5 = "cab184cfc2fe12c0834bc46188c0f330"

SEED = 42

# Windows do not overlap, so one window gives one chance of a false alarm per second.
WINDOW_SECONDS = 1.0

# False alarms allowed per hour of normal driving.
BUDGETS = (1, 5, 20)
CURVE_BUDGETS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 60)

# Percentiles of normal driving that mark the edges of the usual range of a feature.
USUAL_RANGE = (1, 99)

# Timing rule: smallest spread, in messages per window, that an ID is assumed to have.
COUNT_FLOOR = 1.0

# Autoencoder. Fixed before any attack recording was scored, and not searched over.
HIDDEN_SIZE = 256
CODE_SIZE = 32
EPOCHS = 60
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
Z_CLIP = 10.0

# Follow-up: value checks. Fixed before any attack recording was scored with them.
FOLLOWUP_DIR = RESULTS_DIR / "followup"
VALUES_DIR = RAW_DIR / "values"
RIDGE = 0.1
BYTE_STD_FLOOR = 0.01  # of the full byte range
RESIDUAL_FLOOR = 0.1  # in standard deviations of the byte
