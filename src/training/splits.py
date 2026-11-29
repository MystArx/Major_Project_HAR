"""Subject-disjoint train/val/test splits with leakage asserts."""
import numpy as np

from src.config import SPLIT


def subject_split(subjects_per_window, seed):
    ids = np.array(sorted(np.unique(subjects_per_window)))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = int(len(ids))
    n_test = max(1, round(SPLIT["test"] * n))
    n_val = max(1, round(SPLIT["val"] * n))
    test_ids = sorted(ids[:n_test].tolist())
    val_ids = sorted(ids[n_test:n_test + n_val].tolist())
    train_ids = sorted(ids[n_test + n_val:].tolist())

    assert not set(train_ids) & set(val_ids), "train/val subject overlap"
    assert not set(train_ids) & set(test_ids), "train/test subject overlap"
    assert not set(val_ids) & set(test_ids), "val/test subject overlap"
    assert len(train_ids) > 0

    s = np.asarray(subjects_per_window)
    masks = {"train": np.isin(s, train_ids), "val": np.isin(s, val_ids), "test": np.isin(s, test_ids)}
    total = masks["train"].astype(int) + masks["val"].astype(int) + masks["test"].astype(int)
    assert np.all(total == 1), "every window must be in exactly one group"
    return masks, {"train": train_ids, "val": val_ids, "test": test_ids}
