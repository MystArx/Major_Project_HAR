"""All baseline runs: models x datasets x seeds. Optional filters: python -m src.run_baselines cnn pamap2"""
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import BASELINES_DIR, CORE4, DATASETS, DISPLAY_NAMES, MODELS, SEEDS
from src.preprocess.pipeline import load_processed
from src.training.train import DEVICE, run_one


def plot_confusion(cm_sum, title, path):
    cm = np.asarray(cm_sum, dtype=np.float64)
    rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CORE4)), CORE4, rotation=30, ha="right")
    ax.set_yticks(range(len(CORE4)), CORE4)
    for i in range(len(CORE4)):
        for j in range(len(CORE4)):
            ax.text(j, i, f"{rown[i, j]:.2f}", ha="center", va="center",
                    color="white" if rown[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_summary():
    rows = []
    for m in MODELS:
        for d in DATASETS:
            files = sorted((BASELINES_DIR / m / d).glob("metrics_seed*.json"))
            if not files:
                continue
            ms = [json.loads(f.read_text()) for f in files]
            acc = np.array([x["accuracy"] for x in ms])
            f1 = np.array([x["macro_f1"] for x in ms])
            row = {"model": DISPLAY_NAMES[m], "dataset": DISPLAY_NAMES[d], "n_seeds": len(ms),
                   "acc_mean": acc.mean(), "acc_std": np.std(acc),
                   "macro_f1_mean": f1.mean(), "macro_f1_std": np.std(f1)}
            for c in CORE4:
                row[f"f1_{c}"] = float(np.mean([x["per_class"][c]["f1"] for x in ms]))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(BASELINES_DIR / "summary.csv", index=False)
    return df


def main(args):
    models = [a for a in args if a in MODELS] or MODELS
    datasets = [a for a in args if a in DATASETS] or DATASETS
    print(f"device={DEVICE} torch={torch.__version__} cuda={torch.version.cuda}")
    t_all = time.time()
    for m in models:
        for d in datasets:
            X, y, subj, _ = load_processed(d)
            out = BASELINES_DIR / m / d
            out.mkdir(parents=True, exist_ok=True)
            cm_sum = np.zeros((len(CORE4), len(CORE4)), dtype=np.int64)
            for seed in SEEDS:
                print(f"== {m} / {d} / seed {seed}")
                metrics, extras = run_one(m, X, y, subj, seed, verbose=False)
                metrics["dataset"] = d
                (out / f"metrics_seed{seed}.json").write_text(json.dumps(metrics, indent=2))
                if seed == 0:
                    torch.save(extras, out / "model_seed0.pt")
                cm_sum += np.array(metrics["confusion_matrix"])
                print(f"   acc={metrics['accuracy']:.4f} macroF1={metrics['macro_f1']:.4f} "
                      f"best_epoch={metrics['best_epoch']} epochs={metrics['epochs_run']} "
                      f"test_subjects={metrics['subjects']['test']} time={metrics['run_time_s']:.1f}s")
            plot_confusion(cm_sum, f"{DISPLAY_NAMES[m]} on {DISPLAY_NAMES[d]} (all seeds)",
                           out / "confusion_matrix.png")
    df = write_summary()
    pd.set_option("display.width", 200)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"TOTAL TIME: {time.time() - t_all:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
