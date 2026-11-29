"""All project settings in one place (CLAUDE.md Section 3)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT / "datasets"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
EDA_DIR = RESULTS_DIR / "eda"
BASELINES_DIR = RESULTS_DIR / "baselines"
LOGS_DIR = ROOT / "logs"

DATASETS = ["uci_hapt", "wisdm2019", "pamap2", "mhealth"]
DISPLAY_NAMES = {
    "uci_hapt": "UCI-HAR (updated)",
    "wisdm2019": "WISDM 2019",
    "pamap2": "PAMAP2",
    "mhealth": "MHEALTH",
    "cnn": "1D-CNN",
    "lstm": "LSTM",
}

CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]  # m/s^2, rad/s
BODY_LOCATION = {"pamap2": "ankle", "mhealth": "ankle"}

TARGET_HZ = 20
WINDOW_SEC = 3.0
WINDOW_LEN = int(round(WINDOW_SEC * TARGET_HZ))  # 60 samples
OVERLAP = 0.5
STEP = int(round(WINDOW_LEN * (1 - OVERLAP)))  # 30 samples
G = 9.80665

CORE4 = ["WALKING", "SITTING", "STANDING", "STAIRS"]
EXTENDED5 = CORE4 + ["LYING"]

SEEDS = [0, 1, 2, 3, 4]
SPLIT = {"train": 0.7, "val": 0.1, "test": 0.2}

MAX_EPOCHS = 40
PATIENCE = 8
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0

MODELS = ["cnn", "lstm"]
