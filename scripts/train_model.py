"""Train the logistic-regression model baked into retinal_qc/metrics.py.

Trains on ``validation/eyeq_results.csv`` (five raw metrics + EyeQ expert
labels) with the same stratified 50/50 split (seed 42) that
``scripts/validate.py`` reports on, so the held-out numbers describe
exactly the model this script produces. Prints the model constants (paste
them into ``MODEL`` in ``retinal_qc/metrics.py``) and the train/test
figures. Pure NumPy — no scikit-learn needed.

    python scripts/train_model.py
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CLASSES = ["good", "usable", "reject"]
IDX = {c: i for i, c in enumerate(CLASSES)}
L2 = 1.0
EPOCHS = 3000
LEARNING_RATE = 0.5


def load_rows():
    rows = []
    with open(REPO_ROOT / "validation" / "eyeq_results.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "file": r["file"], "expert": r["expert_label"],
                "brightness": float(r["brightness"]),
                "contrast": float(r["contrast"]),
                "sharpness": float(r["sharpness"]),
                "vessel_visibility": float(r["vessel_visibility"]),
                "illumination_uniformity": float(r["illumination_uniformity"]),
            })
    return rows


def features(rs):
    """Six features from the five raw metrics (see metrics._features)."""
    from retinal_qc.metrics import _features

    return np.array([_features(r["brightness"], r["contrast"],
                               r["sharpness"], r["vessel_visibility"],
                               r["illumination_uniformity"]) for r in rs],
                    dtype=np.float64)


def split(rows, seed=42):
    rng = random.Random(seed)
    by_class = {c: [] for c in CLASSES}
    for r in rows:
        by_class[r["expert"]].append(r)
    train, test = [], []
    for lst in by_class.values():
        rng.shuffle(lst)
        half = len(lst) // 2
        train += lst[:half]
        test += lst[half:]
    return train, test


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_lr(X, y, l2=L2):
    n, d = X.shape
    counts = np.bincount(y, minlength=3)
    cw = len(y) / (3.0 * counts)
    W = np.zeros((d, 3))
    b = np.zeros(3)
    Y = np.zeros((n, 3))
    Y[np.arange(n), y] = 1.0
    w = cw[y] / cw[y].mean()
    for _ in range(EPOCHS):
        P = softmax(X @ W + b)
        G = (P - Y) * w[:, None] / n
        W -= LEARNING_RATE * (X.T @ G + (l2 / n) * W)
        b -= LEARNING_RATE * G.sum(axis=0)
    return W, b


def tune_cutoffs(P, y):
    """Score cut-offs tuned for balanced accuracy (train only)."""
    s = P[:, 0] + 0.5 * P[:, 1]
    best = None
    for tg in np.arange(0.50, 0.95, 0.01):
        for ta in np.arange(0.10, 0.70, 0.01):
            if ta >= tg:
                continue
            pred = np.where(s >= tg, 0, np.where(s >= ta, 1, 2))
            bal = float(np.mean([np.mean(pred[y == k] == k)
                                 for k in range(3)]))
            if best is None or bal > best[0]:
                best = (bal, round(float(tg), 2), round(float(ta), 2))
    return best[1], best[2]


def tune_binary_threshold(P, y):
    yb = (y == 2).astype(int)
    best = None
    for thr in np.arange(0.05, 0.90, 0.01):
        pred = (P[:, 2] >= thr).astype(int)
        bal = 0.5 * (np.mean(pred[yb == 1] == 1) +
                     np.mean(pred[yb == 0] == 0))
        if best is None or bal > best[0]:
            best = (bal, round(float(thr), 2))
    return best[1]


def main() -> int:
    rows = load_rows()
    train, test = split(rows)
    ytr = np.array([IDX[r["expert"]] for r in train])
    yte = np.array([IDX[r["expert"]] for r in test])
    Xtr_raw, Xte_raw = features(train), features(test)
    mu, sd = Xtr_raw.mean(axis=0), Xtr_raw.std(axis=0)
    W, b = train_lr((Xtr_raw - mu) / sd, ytr)
    Ptr = softmax((Xtr_raw - mu) / sd @ W + b)
    Pte = softmax((Xte_raw - mu) / sd @ W + b)
    tg, ta = tune_cutoffs(Ptr, ytr)
    bthr = tune_binary_threshold(Ptr, ytr)
    print(f"train n={len(train)}, test n={len(test)}")
    print(f"cut-offs: good >= {tg}, acceptable >= {ta}; "
          f"binary P(reject) >= {bthr}")
    model = {
        "feature_mean": [round(float(x), 6) for x in mu],
        "feature_scale": [round(float(x), 6) for x in sd],
        "coef": [[round(float(x), 6) for x in row] for row in W],
        "intercept": [round(float(x), 6) for x in b],
        "verdict_good": tg * 100.0,
        "verdict_acceptable": ta * 100.0,
        "binary_reject_threshold": bthr,
    }
    print(json.dumps(model, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
