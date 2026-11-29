"""Short end-to-end demo on MHEALTH: raw -> windows -> CNN on the seed-0 split. Writes nothing to results/."""
import time

import numpy as np
import torch

from src.config import CORE4
from src.loaders import load_mhealth
from src.preprocess.pipeline import windows_from_segments
from src.training.train import DEVICE, run_one


def main():
    t0 = time.time()
    print(f"device={DEVICE} torch={torch.__version__}")
    segments = load_mhealth()
    subjects = sorted({s.subject for s in segments})
    print(f"recordings (label segments) found: {len(segments)}; subjects: {len(subjects)} {subjects}")
    X, y, subj, _ = windows_from_segments(segments)
    print(f"window array shape: {X.shape}")
    metrics, _ = run_one("cnn", X, y, subj, seed=0, verbose=True)
    print(f"test subjects: {metrics['subjects']['test']}")
    print(f"accuracy: {metrics['accuracy']:.4f}")
    print(f"macro-F1: {metrics['macro_f1']:.4f}")
    print(f"confusion matrix (rows true, cols pred; {CORE4}):")
    print(np.array(metrics["confusion_matrix"]))
    print(f"run time: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
