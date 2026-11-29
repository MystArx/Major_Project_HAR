"""Shared Segment dataclass and run-length helper."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Segment:
    dataset: str
    subject: str      # prefixed, e.g. "mhealth_03"
    activity: str     # shared label, e.g. "WALKING"
    native: str       # dataset's own label name, e.g. "WALKING_UPSTAIRS"
    fs: float         # sampling rate in Hz
    data: np.ndarray  # (time, 6) float32: acc xyz (m/s^2), gyro xyz (rad/s)


def runs(labels):
    """Yield (start, end, label) for each run of identical consecutive labels (end exclusive)."""
    labels = np.asarray(labels)
    n = len(labels)
    if n == 0:
        return
    change = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    for s, e in zip(starts, ends):
        yield int(s), int(e), labels[s]
