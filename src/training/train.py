"""Training + evaluation of one model on one dataset for one seed (Core-4 windows only)."""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.config import (BATCH_SIZE, CORE4, GRAD_CLIP, LR, MAX_EPOCHS, PATIENCE, WEIGHT_DECAY)
from src.models import build_model
from src.training.splits import subject_split

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def core4(X, y, subjects):
    """Keep Core-4 windows; labels 0-3 in CORE4 order."""
    keep = np.isin(y, CORE4)
    lab = np.array([CORE4.index(c) for c in y[keep]], dtype=np.int64)
    return X[keep], lab, subjects[keep]


@torch.no_grad()
def predict(model, X, batch=1024):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(DEVICE)
        out.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def run_one(model_name, X, y, subjects, seed, verbose=True):
    """X, y (shared label strings), subjects: full processed arrays of one dataset."""
    t_start = time.time()
    set_seed(seed)
    rng = np.random.default_rng(seed)
    X, y, subjects = core4(X, y, subjects)
    C = len(CORE4)
    masks, groups = subject_split(subjects, seed)
    Xtr, ytr = X[masks["train"]], y[masks["train"]]
    Xva, yva = X[masks["val"]], y[masks["val"]]
    Xte, yte = X[masks["test"]], y[masks["test"]]

    # 1. per-channel z-score fitted on training windows only
    mean = Xtr.reshape(-1, X.shape[2]).mean(0)
    std = Xtr.reshape(-1, X.shape[2]).std(0) + 1e-6
    norm = lambda a: ((a - mean) / std).astype(np.float32)
    Xtr, Xva, Xte = norm(Xtr), norm(Xva), norm(Xte)

    # 2. class weights w_c = N / (C * N_c)
    Nc = np.bincount(ytr, minlength=C).astype(np.float64)
    w = len(ytr) / (C * Nc)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE))

    model = build_model(model_name, C, X.shape[2]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)

    Xtr_t = torch.from_numpy(Xtr).to(DEVICE)
    ytr_t = torch.from_numpy(ytr).to(DEVICE)
    best_f1, best_epoch, best_state, bad, epochs_run = -1.0, 0, None, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(Xtr))).to(DEVICE)
        total_loss = 0.0
        for i in range(0, len(perm), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            opt.zero_grad()
            loss = criterion(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            total_loss += loss.item() * len(idx)
        sched.step()
        epochs_run = epoch
        val_f1 = f1_score(yva, predict(model, Xva), average="macro", labels=list(range(C)), zero_division=0)
        if verbose:
            print(f"    epoch {epoch:2d} loss {total_loss / len(Xtr):.4f} val_macroF1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, best_epoch, bad = val_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    pred = predict(model, Xte)
    labels = list(range(C))
    p, r, f, s = precision_recall_fscore_support(yte, pred, labels=labels, zero_division=0)
    metrics = {
        "model": model_name,
        "seed": seed,
        "accuracy": float(accuracy_score(yte, pred)),
        "macro_f1": float(f1_score(yte, pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(yte, pred, average="weighted", labels=labels, zero_division=0)),
        "best_val_macro_f1": float(best_f1),
        "best_epoch": int(best_epoch),
        "epochs_run": int(epochs_run),
        "class_names": CORE4,
        "per_class": {CORE4[k]: {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]),
                                 "support": int(s[k])} for k in labels},
        "confusion_matrix": confusion_matrix(yte, pred, labels=labels).tolist(),
        "subjects": groups,
        "n_windows": {"train": int(len(ytr)), "val": int(len(yva)), "test": int(len(yte))},
        "device": DEVICE,
        "run_time_s": float(time.time() - t_start),
    }
    extras = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
              "class_names": CORE4, "norm_mean": mean, "norm_std": std}
    return metrics, extras
