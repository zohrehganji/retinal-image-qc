"""Train the OCTA logistic-regression model baked into retinal_qc/metrics.py.

Trains on a CSV of OCTA images (five raw metrics + expert labels) with
the same recipe as ``scripts/train_model.py`` (multinomial logistic
regression, L2 = 1.0, inverse-frequency class weights), then prints the
model constants (paste them into ``MODEL_OCTA`` in
``retinal_qc/metrics.py``) and the figures. Training uses the sOCTA
train split and evaluation the sOCTA test split, so the held-out
figures are on the dataset's own test images. It also evaluates the
current fundus model on the same OCTA rows, so the saturation problem
it fixes is visible in the numbers. Pure NumPy.

The CSVs are produced by ``scripts/score_octa.py`` (columns: file,
expert_label, brightness, contrast, sharpness, vessel_visibility,
illumination_uniformity).

    python scripts/train_oct_model.py --train-csv validation/socta_results.csv \
        --test-csv validation/socta_test_results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from retinal_qc.metrics import _features, grade_probabilities  # noqa: E402
from scripts.train_model import (  # noqa: E402
    CLASSES, IDX, train_lr, tune_binary_threshold, tune_cutoffs,
)


def load_rows(path: Path):
    rows = []
    with open(path, newline="") as fh:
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
    return np.array([_features(r["brightness"], r["contrast"],
                               r["sharpness"], r["vessel_visibility"],
                               r["illumination_uniformity"]) for r in rs],
                    dtype=np.float64)


def probs_with_model(rows, model):
    """P(good/usable/reject) per row under a given baked-in model dict."""
    mu = np.array(model["feature_mean"])
    sd = np.array(model["feature_scale"])
    W = np.array(model["coef"])
    b = np.array(model["intercept"])
    X = features(rows)
    z = (X - mu) / sd @ W + b
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True,
                        help="OCTA metrics CSV for training (sOCTA train split)")
    parser.add_argument("--test-csv", type=Path, required=True,
                        help="OCTA metrics CSV for held-out evaluation "
                             "(sOCTA test split)")
    args = parser.parse_args()

    train = load_rows(args.train_csv)
    test = load_rows(args.test_csv)
    ytr = np.array([IDX[r["expert"]] for r in train])
    yte = np.array([IDX[r["expert"]] for r in test])
    Xtr_raw, Xte_raw = features(train), features(test)
    mu, sd = Xtr_raw.mean(axis=0), Xtr_raw.std(axis=0)
    W, b = train_lr((Xtr_raw - mu) / sd, ytr)

    # Held-out figures for the new OCTA model.
    from scripts.train_model import softmax
    Ptr = softmax((Xtr_raw - mu) / sd @ W + b)
    Pte = softmax((Xte_raw - mu) / sd @ W + b)
    tg, ta = tune_cutoffs(Ptr, ytr)
    bthr = tune_binary_threshold(Ptr, ytr)

    # The current fundus model on the same OCTA rows (saturation check).
    from retinal_qc.metrics import MODEL
    P_fundus = probs_with_model(train + test, MODEL)
    s_fundus = P_fundus[:, 0] + 0.5 * P_fundus[:, 1]
    print(f"OCTA rows: train n={len(train)}, test n={len(test)}")
    print(f"fundus model on OCTA: score range "
          f"{s_fundus.min() * 100:.1f}-{s_fundus.max() * 100:.1f}, "
          f"mean {s_fundus.mean() * 100:.1f}; "
          f"fraction scoring exactly 100.0: "
          f"{np.mean(s_fundus >= 0.9995):.1%}")

    print(f"OCTA model cut-offs: good >= {tg}, acceptable >= {ta}; "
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

    # Held-out test figures for the OCTA model (reuse validate.report).
    from scripts.validate import report
    test_rows = []
    for r, p in zip(test, Pte):
        overall = 100.0 * (p[0] + 0.5 * p[1])
        from retinal_qc.metrics import verdict_for
        # NOTE: verdict_for uses the fundus cut-offs; use OCTA cut-offs.
        verdict = ("good" if overall >= tg * 100 else
                   "acceptable" if overall >= ta * 100 else "poor")
        test_rows.append({
            "file": r["file"], "expert": r["expert"],
            "overall": round(overall, 1), "verdict": verdict,
            "p_reject": float(p[2]),
        })
    report(test_rows, "OCTA test half (held out)",
           binary_threshold=bthr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
