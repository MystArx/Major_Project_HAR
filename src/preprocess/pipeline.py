"""Resample every segment to 20 Hz, cut 3 s windows (50% overlap) inside segments, save .npz.

No normalisation here: it is fitted on training subjects only, inside training.
Run: python -m src.preprocess.pipeline [dataset ...]
"""
import sys
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from src.config import DATASETS, PROCESSED_DIR, STEP, TARGET_HZ, WINDOW_LEN


def resample(data, fs):
    if fs == TARGET_HZ:
        return data
    frac = Fraction(TARGET_HZ / fs).limit_denominator(100)
    return resample_poly(data, frac.numerator, frac.denominator, axis=0).astype(np.float32)


def windows_from_segments(segments):
    X, y, subj, native = [], [], [], []
    for seg in segments:
        d = resample(seg.data, seg.fs)
        if len(d) < WINDOW_LEN:
            continue
        for s in range(0, len(d) - WINDOW_LEN + 1, STEP):
            X.append(d[s:s + WINDOW_LEN])
            y.append(seg.activity)
            subj.append(seg.subject)
            native.append(seg.native)
    X = np.stack(X).astype(np.float32) if X else np.zeros((0, WINDOW_LEN, 6), np.float32)
    return X, np.array(y), np.array(subj), np.array(native)


def process(name):
    from src.loaders import LOADERS
    segments = LOADERS[name]()
    X, y, subj, native = windows_from_segments(segments)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / f"{name}.npz"
    np.savez_compressed(out, X=X, y=y, subject=subj, native=native)
    return segments, X, y, subj


def load_processed(name):
    d = np.load(PROCESSED_DIR / f"{name}.npz", allow_pickle=False)
    return d["X"], d["y"], d["subject"], d["native"]


def main(names):
    from src.config import EXTENDED5
    for name in names:
        segments, X, y, subj = process(name)
        counts = {c: int((y == c).sum()) for c in EXTENDED5}
        print(f"{name}: segments={len(segments)} subjects={len(np.unique(subj))} X={X.shape} "
              f"dtype={X.dtype} NaN={int(np.isnan(X).sum())}")
        print(f"  counts: {counts}  total={len(y)}")


if __name__ == "__main__":
    main(sys.argv[1:] or DATASETS)
