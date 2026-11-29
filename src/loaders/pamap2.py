"""PAMAP2 (UCI 231), Protocol files, ankle IMU (+-16 g accelerometer, gyroscope)."""
import numpy as np
import pandas as pd

from src.config import RAW_DIR
from .common import Segment, runs
from .taxonomy import PAMAP2

FS = 100.0
ANKLE_OFFSET = 37
MAX_NAN_FRAC = 0.10


def _find_files(raw_dir):
    files = [p for p in (raw_dir / "PAMAP2").rglob("subject1*.dat") if p.parent.name == "Protocol"]
    return sorted(files)


def load_pamap2(raw_dir=RAW_DIR):
    o = ANKLE_OFFSET
    cols = [o + 1, o + 2, o + 3, o + 7, o + 8, o + 9]
    segments = []
    for path in _find_files(raw_dir):
        sid = path.stem.replace("subject", "")
        arr = pd.read_csv(path, sep=r"\s+", header=None).to_numpy(np.float64)
        act = arr[:, 1].astype(np.int64)
        sensors = arr[:, cols]
        for s, e, a in runs(act):
            if int(a) not in PAMAP2:
                continue
            seg = sensors[s:e]
            if np.isnan(seg).mean() > MAX_NAN_FRAC:
                continue
            seg = pd.DataFrame(seg).interpolate(method="linear", limit_direction="both").to_numpy()
            shared, native = PAMAP2[int(a)]
            segments.append(Segment("pamap2", f"pamap2_{sid}", shared, native, FS,
                                    seg.astype(np.float32)))
    return segments
