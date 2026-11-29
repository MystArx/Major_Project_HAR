"""Independent re-check of saved baseline results (uses saved files only)."""
import json

import numpy as np

from src.config import BASELINES_DIR, CORE4, DATASETS, MODELS, SEEDS
from src.preprocess.pipeline import load_processed


def macro_f1_from_cm(cm):
    f1s = []
    for k in range(cm.shape[0]):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def main():
    all_ok, n_runs = True, 0
    for d in DATASETS:
        _, y, subj, _ = load_processed(d)
        core = np.isin(y, CORE4)
        for m in MODELS:
            for seed in SEEDS:
                path = BASELINES_DIR / m / d / f"metrics_seed{seed}.json"
                n_runs += 1
                if not path.exists():
                    print(f"FAILED {m}/{d}/seed{seed}: missing {path}")
                    all_ok = False
                    continue
                r = json.loads(path.read_text())
                s = r["subjects"]
                tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
                errs = []
                if tr & va or tr & te or va & te:
                    errs.append("subject groups overlap")
                cm = np.array(r["confusion_matrix"], dtype=np.int64)
                n_test_data = int((core & np.isin(subj, list(te))).sum())
                if not (cm.sum() == r["n_windows"]["test"] == n_test_data):
                    errs.append(f"test count mismatch cm={cm.sum()} saved={r['n_windows']['test']} data={n_test_data}")
                acc = np.trace(cm) / cm.sum()
                if abs(acc - r["accuracy"]) >= 1e-9:
                    errs.append(f"accuracy {acc} vs {r['accuracy']}")
                mf1 = macro_f1_from_cm(cm)
                if abs(mf1 - r["macro_f1"]) >= 1e-9:
                    errs.append(f"macro_f1 {mf1} vs {r['macro_f1']}")
                status = "OK" if not errs else "FAILED " + "; ".join(errs)
                all_ok &= not errs
                print(f"{m:4s} {d:9s} seed{seed}: n_test={cm.sum():5d} acc={acc:.4f} macroF1={mf1:.4f} {status}")
    print(f"{n_runs} runs checked")
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
