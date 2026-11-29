"""Step-2 data checks: subjects per dataset, segments, and the units check
(mean acceleration magnitude during STANDING, should be close to 9.81 m/s^2) plus which axis carries gravity.
Run: python -m src.loaders.check_loaders
"""
import time

import numpy as np

from src.config import CHANNELS, DATASETS
from src.loaders import LOADERS


def main():
    for name in DATASETS:
        t0 = time.time()
        segs = LOADERS[name]()
        subjects = sorted({s.subject for s in segs})
        stand = [s.data for s in segs if s.activity == "STANDING"]
        allstand = np.concatenate(stand)
        mag = np.linalg.norm(allstand[:, :3], axis=1).mean()
        axis_means = allstand.mean(0)
        gyro_abs = np.abs(np.concatenate([s.data for s in segs])[:, 3:]).mean()
        fs = sorted({s.fs for s in segs})
        print(f"{name}: subjects={len(subjects)} segments={len(segs)} fs={fs} "
              f"NaN={sum(int(np.isnan(s.data).sum()) for s in segs)} load_time={time.time() - t0:.1f}s")
        print(f"  STANDING mean |acc| = {mag:.3f} m/s^2")
        print("  STANDING per-channel mean: " + ", ".join(f"{c}={v:.3f}" for c, v in zip(CHANNELS, axis_means)))
        print(f"  mean |gyro| over all segments = {gyro_abs:.4f}")
        print(f"  subjects: {subjects}")


if __name__ == "__main__":
    main()
