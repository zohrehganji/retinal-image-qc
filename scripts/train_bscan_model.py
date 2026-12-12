"""Train the B-scan logistic-regression model baked into metrics.py.

Trains on ``validation/bscan_results.csv`` (eight B-scan metrics +
OIMHS expert quality labels; built by ``scripts/score_bscan.py``)
with the same recipe as ``scripts/train_model.py`` (multinomial
logistic regression, inverse-frequency class weights), then prints
the model constants (paste them into ``MODEL_BSCAN`` in
``retinal_qc/metrics.py``) and the held-out figures. Pure NumPy.
Two deviations from the fundus/OCTA recipe, both chosen by eye-level
5-fold cross-validation on the training half only (balanced accuracy
/ AUC: 0.624/0.919 for the plain recipe, 0.638/0.933 with these):
L2 = 10 instead of 1, and two derived features (see
``retinal_qc.metrics._bscan_features``).

The split is by eye, not by image: B-scans from one eye are adjacent
slices of one volume and are highly correlated, so an image-level
split would leak. Eyes are stratified by defect burden (all-good /
<=25% defect images / >25%) and split 50/50 with seed 42
(``scripts.validate.bscan_eye_split``), so the held-out figures are
on eyes the model never saw.

    python scripts/train_bscan_model.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from retinal_qc.metrics import _bscan_features  # noqa: E402
from scripts.train_model import (  # noqa: E402
    CLASSES, IDX, softmax, train_lr, tune_binary_threshold, tune_cutoffs,
)
from scripts.validate import bscan_eye_split, report  # noqa: E402

METRIC_KEYS = ["snr", "noise", "layer_sharpness", "band_contrast",
               "shadow_fraction", "band_occupancy", "band_position",
               "band_brightness"]


def load_rows(path: Path):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "file": r["file"], "eye": int(r["eye"]),
                "expert": r["expert_label"],
                **{k: float(r[k]) for k in METRIC_KEYS},
            })
    return rows


def features(rs):
    return np.array([_bscan_features(r) for r in rs], dtype=np.float64)


def main() -> int:
    rows = load_rows(REPO_ROOT / "validation" / "bscan_results.csv")
    train, test = bscan_eye_split(rows)
    ytr = np.array([IDX[r["expert"]] for r in train])
    yte = np.array([IDX[r["expert"]] for r in test])
    Xtr_raw, Xte_raw = features(train), features(test)
    mu, sd = Xtr_raw.mean(axis=0), Xtr_raw.std(axis=0)
    W, b = train_lr((Xtr_raw - mu) / sd, ytr, l2=10.0)
    Ptr = softmax((Xtr_raw - mu) / sd @ W + b)
    Pte = softmax((Xte_raw - mu) / sd @ W + b)
    tg, ta = tune_cutoffs(Ptr, ytr)
    bthr = tune_binary_threshold(Ptr, ytr)

    from collections import Counter
    print(f"train n={len(train)} ({len(set(r['eye'] for r in train))} eyes), "
          f"test n={len(test)} ({len(set(r['eye'] for r in test))} eyes)")
    print("train labels:", dict(Counter(r["expert"] for r in train)))
    print("test labels:", dict(Counter(r["expert"] for r in test)))
    print(f"B-scan model cut-offs: good >= {tg}, acceptable >= {ta}; "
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

    for label, rs, P in [("B-scan train half (model trained here)",
                          train, Ptr),
                         ("B-scan test half (held-out eyes)", test, Pte)]:
        out = []
        for r, p in zip(rs, P):
            overall = 100.0 * (p[0] + 0.5 * p[1])
            verdict = ("good" if overall >= tg * 100 else
                       "acceptable" if overall >= ta * 100 else "poor")
            out.append({"file": r["file"], "expert": r["expert"],
                        "overall": round(overall, 1), "verdict": verdict,
                        "p_reject": float(p[2])})
        report(out, label, binary_threshold=bthr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
