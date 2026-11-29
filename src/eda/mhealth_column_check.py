"""Evidence check for the MHEALTH left-ankle column swap (FIX_MHEALTH.md step 2).

From the raw MHEALTH logs, mean per-sample vector magnitude per activity for 0-based columns 8-10
(README "gyroscope") and columns 11-13 x pi/180 (README "magnetometer", read as deg/s -> rad/s).
Run: python -m src.eda.mhealth_column_check
"""
import numpy as np
import pandas as pd

from src.config import RAW_DIR
from src.loaders.taxonomy import MHEALTH

ORDER = ["STANDING", "SITTING", "LYING", "WALKING", "STAIRS"]


def main():
    root = RAW_DIR / "MHEALTH" / "MHEALTHDATASET"
    a_by, b_by = {c: [] for c in ORDER}, {c: [] for c in ORDER}
    for i in range(1, 11):
        arr = pd.read_csv(root / f"mHealth_subject{i}.log", sep=r"\s+", header=None).to_numpy(np.float64)
        lab = arr[:, 23].astype(int)
        for lid, (shared, _) in MHEALTH.items():
            m = lab == lid
            a_by[shared].append(np.linalg.norm(arr[m][:, 8:11], axis=1))
            b_by[shared].append(np.linalg.norm(arr[m][:, 11:14] * np.pi / 180, axis=1))
    print("MHEALTH left ankle, raw 50 Hz samples, mean vector magnitude per activity")
    print(f"{'activity':10s} {'n_samples':>9s} {'cols 8-10 (as given)':>21s} {'cols 11-13 x pi/180':>21s}")
    for c in ORDER:
        a, b = np.concatenate(a_by[c]), np.concatenate(b_by[c])
        print(f"{c:10s} {len(a):9d} {a.mean():21.4f} {b.mean():21.4f}")


if __name__ == "__main__":
    main()
