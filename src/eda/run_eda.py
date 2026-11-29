"""Class-distribution plots and dataset summary table from the processed .npz files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CORE4, DATASETS, DISPLAY_NAMES, EDA_DIR, EXTENDED5
from src.preprocess.pipeline import load_processed


def main():
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in DATASETS:
        _, y, subj, _ = load_processed(d)
        counts = [int((y == c).sum()) for c in EXTENDED5]
        fig, ax = plt.subplots(figsize=(7, 3.6))
        bars = ax.barh(EXTENDED5[::-1], counts[::-1], color="#3b6ea5")
        for b, v in zip(bars, counts[::-1]):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {v}", va="center")
        ax.set_xlabel("Number of 3 s windows at 20 Hz")
        ax.set_title(f"{DISPLAY_NAMES[d]}: windows per class")
        ax.set_xlim(0, max(counts) * 1.15 if max(counts) else 1)
        fig.tight_layout()
        fig.savefig(EDA_DIR / f"{d}_class_dist.png", dpi=150)
        plt.close(fig)
        per_subj = pd.Series(subj).value_counts()
        row = {"dataset": DISPLAY_NAMES[d], "subjects": int(len(per_subj)), "total_windows": int(len(y)),
               "core4_windows": int(np.isin(y, CORE4).sum())}
        row.update({c: n for c, n in zip(EXTENDED5, counts)})
        row.update({"min_windows_per_subject": int(per_subj.min()),
                    "median_windows_per_subject": float(per_subj.median()),
                    "max_windows_per_subject": int(per_subj.max())})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(EDA_DIR / "dataset_summary.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
