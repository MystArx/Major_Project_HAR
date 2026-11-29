"""UCI-HAR updated (Smartphone-Based Recognition of HAR and Postural Transitions, UCI 341)."""
import re

import numpy as np

from src.config import G, RAW_DIR
from .common import Segment
from .taxonomy import UCI_HAPT

FS = 50.0


def load_uci_hapt(raw_dir=RAW_DIR):
    root = raw_dir / "UCI_HAPT" / "RawData"
    labels = np.loadtxt(root / "labels.txt", dtype=np.int64)  # exp, user, act, start, end (1-based incl.)
    segments = []
    cache = {}
    for exp, user, act, start, end in labels:
        if act not in UCI_HAPT:  # 7-12 are postural transitions
            continue
        key = (exp, user)
        if key not in cache:
            acc = np.loadtxt(root / f"acc_exp{exp:02d}_user{user:02d}.txt") * G
            gyr = np.loadtxt(root / f"gyro_exp{exp:02d}_user{user:02d}.txt")
            n = min(len(acc), len(gyr))
            cache[key] = np.hstack([acc[:n], gyr[:n]]).astype(np.float32)
        data = cache[key][start - 1:end]
        shared, native = UCI_HAPT[act]
        segments.append(Segment("uci_hapt", f"uci_hapt_{user:02d}", shared, native, FS, data))
    return segments
