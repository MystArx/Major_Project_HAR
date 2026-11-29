"""WISDM 2019 (UCI 507), phone accelerometer + gyroscope, resampled to a uniform 20 Hz grid."""
import numpy as np
import pandas as pd

from src.config import RAW_DIR, TARGET_HZ, WINDOW_SEC
from .common import Segment, runs
from .taxonomy import WISDM2019

MAX_GAP_S = 1.0
MIN_SEG_S = WINDOW_SEC  # 3 s


def _read(path):
    df = pd.read_csv(path, header=None, names=["subject", "act", "t", "x", "y", "z"],
                     dtype=str, on_bad_lines="skip")
    df["z"] = df["z"].str.replace(";", "", regex=False)
    df["act"] = df["act"].str.strip()
    for c in ["subject", "t", "x", "y", "z"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna()
    return df


def _prep(df):
    """Sort by time, drop duplicate timestamps; return (t seconds, xyz)."""
    df = df.sort_values("t").drop_duplicates("t")
    t = df["t"].to_numpy(np.float64) / 1e9
    return t, df[["x", "y", "z"]].to_numpy(np.float64)


def _bad_mask(grid, t):
    """Grid points strictly inside a gap longer than MAX_GAP_S between consecutive samples."""
    bad = np.zeros(len(grid), dtype=bool)
    gaps = np.flatnonzero(np.diff(t) > MAX_GAP_S)
    for i in gaps:
        bad |= (grid > t[i]) & (grid < t[i + 1])
    return bad


def load_wisdm2019(raw_dir=RAW_DIR):
    root = raw_dir / "WISDM_2019" / "wisdm-dataset" / "raw" / "phone"
    segments = []
    for acc_path in sorted((root / "accel").glob("data_*_accel_phone.txt")):
        sid = acc_path.name.split("_")[1]
        gyr_path = root / "gyro" / f"data_{sid}_gyro_phone.txt"
        if not gyr_path.exists():
            continue
        acc_df, gyr_df = _read(acc_path), _read(gyr_path)
        for letter, (shared, native) in WISDM2019.items():
            a = acc_df[acc_df["act"] == letter]
            g = gyr_df[gyr_df["act"] == letter]
            if len(a) < 2 or len(g) < 2:
                continue
            ta, xa = _prep(a)
            tg, xg = _prep(g)
            t0, t1 = max(ta[0], tg[0]), min(ta[-1], tg[-1])
            if t1 - t0 < MIN_SEG_S:
                continue
            grid = np.arange(t0, t1, 1.0 / TARGET_HZ)
            data = np.empty((len(grid), 6), dtype=np.float64)
            for k in range(3):
                data[:, k] = np.interp(grid, ta, xa[:, k])
                data[:, 3 + k] = np.interp(grid, tg, xg[:, k])
            good = ~(_bad_mask(grid, ta) | _bad_mask(grid, tg))
            min_len = int(round(MIN_SEG_S * TARGET_HZ))
            for s, e, ok in runs(good):
                if ok and e - s >= min_len:
                    segments.append(Segment("wisdm2019", f"wisdm2019_{sid}", shared, native,
                                            float(TARGET_HZ), data[s:e].astype(np.float32)))
    return segments
