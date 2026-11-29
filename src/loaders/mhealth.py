"""MHEALTH (UCI 319), left-ankle unit: acc xyz (0-based cols 5-7, m/s^2), gyro xyz (cols 11-13, deg/s -> rad/s).

Column swap: the MHEALTH README lists the left-ankle gyroscope as 0-based cols 8-10 and the magnetometer
as cols 11-13. The data shows these are swapped: cols 8-10 have magnitude ~1.0 in every activity (incl.
standing/sitting/lying), as a magnetometer would, while cols 11-13 are ~0 when still and grow with
movement, as a gyroscope would. We therefore use cols 11-13 as the gyroscope (deg/s, x pi/180).
This is our own analysis (no official erratum found); evidence in docs/preprocessing_decisions.md
and logs/mhealth_column_check.txt.
"""
import numpy as np
import pandas as pd

from src.config import RAW_DIR
from .common import Segment, runs
from .taxonomy import MHEALTH

FS = 50.0
ACC_COLS = [5, 6, 7]       # m/s^2
GYRO_COLS = [11, 12, 13]   # deg/s (README calls these magnetometer; see module docstring)
DEG2RAD = np.pi / 180.0
LABEL_COL = 23


def load_mhealth(raw_dir=RAW_DIR):
    root = raw_dir / "MHEALTH" / "MHEALTHDATASET"
    segments = []
    for i in range(1, 11):
        arr = pd.read_csv(root / f"mHealth_subject{i}.log", sep=r"\s+", header=None).to_numpy(np.float64)
        lab = arr[:, LABEL_COL].astype(np.int64)
        sensors = np.hstack([arr[:, ACC_COLS], arr[:, GYRO_COLS] * DEG2RAD]).astype(np.float32)
        for s, e, a in runs(lab):
            if int(a) not in MHEALTH:
                continue
            shared, native = MHEALTH[int(a)]
            segments.append(Segment("mhealth", f"mhealth_{i:02d}", shared, native, FS, sensors[s:e]))
    return segments
