"""Reproduce the EyeQ fundus, sOCTA OCTA and OIMHS B-scan validation.

Reads the per-image raw metrics in ``validation/eyeq_results.csv`` (fundus,
one row per image: expert label plus the five metrics this package
computed) and scores them with the fundus model shipped in
``retinal_qc/metrics.py``, then reports agreement with the expert labels:
accuracy, balanced accuracy, the confusion matrix, the AUC for
good-vs-reject, and the reject-called-good rate — plus the binary QC-gate
figures (reject vs usable+good). It also repeats the numbers on the
stratified 50/50 train/test split (seed 42) that the fundus model was
trained on, so the held-out figures can be checked without re-running
the training.

With ``--octa-csv`` it additionally reports the OCTA validation:
``validation/socta_test_results.csv`` (sOCTA test-split rows) scored with
the OCTA model and its cut-offs, plus the fundus model on the same rows
to show the saturation it fixes. The OCTA model was trained on
``validation/socta_results.csv`` (the sOCTA train split), so the test
split is held out.

With ``--bscan-csv`` it additionally reports the structural OCT B-scan
validation: ``validation/bscan_results.csv`` (OIMHS rows) scored with
the B-scan model, split by eye (see ``bscan_eye_split``) so the
held-out half is eyes the model never saw. It also checks that every
row routes to the B-scan model under the modality rule.

With ``--rescore`` it scores the images again from scratch instead of
reading the CSV. That needs the images and a manifest CSV with
``file,expert_label`` columns (expert labels: good / usable / reject):

    python scripts/validate.py --rescore --images /path/to/eyeq --manifest manifest.csv

How the data was obtained (images are not in this repo — they are large
and belong to their original datasets):

* Fundus expert labels: the EyeQ dataset (Fu et al., MICCAI 2019),
  ``Label_EyeQ_train.csv`` from https://github.com/HzFu/EyeQ
  (0 = Good, 1 = Usable, 2 = Reject).
* Fundus images: the EyePACS train photographs those labels refer to,
  via the ``bumbledeep/eyepacs`` mirror on Hugging Face. Its rows are
  in exactly the same order as Kaggle's ``trainLabels.csv`` (verified
  100/100 at two offsets), which is how each EyeQ filename was matched
  to its image.
* Fundus sample: the first 2,000 EyePACS train rows, keeping the 718
  that have an EyeQ train label (462 good / 101 usable / 155 reject).
* OCTA labels: the sOCTA-3x3-10k subset of OCTA-25K-IQA-SEG (Wang et
  al., arXiv:2107.10476), Zenodo 10.5281/zenodo.5075429, CC BY 4.0.
  Folder 0 = ungradable, 1 = gradable, 2 = outstanding (confirmed from
  the authors' COIPS code and the per-class counts in the paper). The
  mapping to this tool's grades is outstanding -> good, gradable ->
  usable, ungradable -> reject.
* OCTA sample: 500 images per class from the dataset's train split
  (n=1,500; ``validation/socta_results.csv``) and 500 per class from
  its test split, except outstanding, which has only 412 test images
  (n=1,412; ``validation/socta_test_results.csv``), sampled with seed
  42. The images were scored with ``scripts/score_octa.py``.
* B-scan labels and images: the OIMHS dataset (Ye et al., Scientific
  Data 2023, doi:10.1038/s41597-023-02675-1; Figshare
  doi:10.6084/m9.figshare.23508453, CC0) — 3,859 structural OCT
  B-scans from 125 eyes of 119 macular-hole patients (Spectralis),
  each graded on low signal strength, signal shield and image blur
  (1 = defect present in the file; see ``scripts/score_bscan.py``).
  Grades here are by defect count: 0 -> good, 1 -> usable,
  2-3 -> reject. All 3,859 images were scored with
  ``scripts/score_bscan.py`` into ``validation/bscan_results.csv``.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from retinal_qc.metrics import (  # noqa: E402
    BINARY_REJECT_THRESHOLD, BSCAN_BINARY_REJECT_THRESHOLD, MODEL,
    MODEL_OCTA, OCTA_BINARY_REJECT_THRESHOLD, OCTA_VERDICT_ACCEPTABLE,
    OCTA_VERDICT_GOOD, score_bscan, score_from_metrics,
)

CLASSES = ["good", "usable", "reject"]
VERDICTS = ["good", "acceptable", "poor"]
# EyeQ label -> the verdict this tool should ideally produce.
EXPECTED = {"good": "good", "usable": "acceptable", "reject": "poor"}


def _row_from_metrics(r: dict, model: dict | None = None,
                      verdict_good: float | None = None,
                      verdict_acceptable: float | None = None) -> dict:
    scored = score_from_metrics(
        float(r["brightness"]), float(r["contrast"]),
        float(r["sharpness"]), float(r["vessel_visibility"]),
        float(r["illumination_uniformity"]), model=model,
        verdict_good=verdict_good, verdict_acceptable=verdict_acceptable)
    return {
        "file": r["file"],
        "expert": r["expert_label"],
        "overall": scored["overall_score"],
        "verdict": scored["verdict"],
        "p_reject": scored["probabilities"]["reject"],
    }


def read_results_csv(path: Path, model: dict | None = None,
                     verdict_good: float | None = None,
                     verdict_acceptable: float | None = None) -> list[dict]:
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(_row_from_metrics(r, model, verdict_good,
                                          verdict_acceptable))
    return rows


BSCAN_METRIC_KEYS = ["snr", "noise", "layer_sharpness", "band_contrast",
                     "shadow_fraction", "band_occupancy", "band_position",
                     "band_brightness"]


def read_bscan_csv(path: Path) -> list[dict]:
    """OIMHS rows scored with the shipped B-scan model."""
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            scored = score_bscan({k: float(r[k])
                                  for k in BSCAN_METRIC_KEYS})
            rows.append({
                "file": r["file"],
                "eye": int(r["eye"]),
                "expert": r["expert_label"],
                "overall": scored["overall_score"],
                "verdict": scored["verdict"],
                "p_reject": scored["probabilities"]["reject"],
                "row_col_std": float(r["row_col_std"]),
                "channel_diff": float(r["channel_diff"]),
            })
    return rows


def bscan_eye_split(rows: list[dict], seed: int = 42):
    """Split B-scan rows by eye, stratified by eye defect burden.

    B-scans from one eye are adjacent slices of one volume, so the
    split is by eye: no eye appears in both halves. Eyes are
    stratified as all-good / <=25% defect images / >25% and split
    50/50 within each stratum. Rows need ``eye`` and ``expert`` keys.
    """
    by_eye: dict[int, list[dict]] = {}
    for r in rows:
        by_eye.setdefault(r["eye"], []).append(r)
    strata: dict[str, list[int]] = {"all_good": [], "low": [], "high": []}
    for eye, rs in by_eye.items():
        frac = sum(1 for r in rs if r["expert"] != "good") / len(rs)
        key = "all_good" if frac == 0 else "low" if frac <= 0.25 else "high"
        strata[key].append(eye)
    rng = random.Random(seed)
    train_eyes: set[int] = set()
    test_eyes: set[int] = set()
    for eyes in strata.values():
        eyes = sorted(eyes)
        rng.shuffle(eyes)
        half = len(eyes) // 2
        train_eyes.update(eyes[:half])
        test_eyes.update(eyes[half:])
    train = [r for r in rows if r["eye"] in train_eyes]
    test = [r for r in rows if r["eye"] in test_eyes]
    return train, test


def rescore(images_dir: Path, manifest: Path) -> list[dict]:
    from retinal_qc.metrics import assess

    rows = []
    with open(manifest, newline="") as fh:
        for r in csv.DictReader(fh):
            result = assess(str(images_dir / r["file"]))
            rows.append({
                "file": r["file"],
                "expert": r["expert_label"],
                "overall": result["overall_score"],
                "verdict": result["verdict"],
                "p_reject": result["probabilities"]["reject"],
            })
    return rows


def auc_good_vs_reject(rows: list[dict]) -> float:
    pos = [r["overall"] for r in rows if r["expert"] == "good"]
    neg = [r["overall"] for r in rows if r["expert"] == "reject"]
    wins = ties = 0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1
            elif p == n:
                ties += 0.5
    return (wins + ties) / (len(pos) * len(neg))


def report(rows: list[dict], label: str,
           binary_threshold: float = BINARY_REJECT_THRESHOLD) -> None:
    cm = Counter((r["expert"], r["verdict"]) for r in rows)
    acc = sum(1 for r in rows if r["verdict"] == EXPECTED[r["expert"]]) / len(rows)
    recalls = []
    for expert in CLASSES:
        sub = [r for r in rows if r["expert"] == expert]
        recalls.append(
            sum(1 for r in sub if r["verdict"] == EXPECTED[expert]) / len(sub))
    bal_acc = sum(recalls) / len(recalls)
    rej_as_good = cm[("reject", "good")] / sum(
        cm[("reject", v)] for v in VERDICTS)
    # Binary QC gate: reject vs usable+good at the tuned P(reject) cut-off.
    yb = [1 if r["expert"] == "reject" else 0 for r in rows]
    pred = [1 if r["p_reject"] >= binary_threshold else 0 for r in rows]
    bin_acc = sum(1 for a, p in zip(yb, pred) if a == p) / len(rows)
    sens = sum(1 for a, p in zip(yb, pred) if a == 1 and p == 1) / sum(yb)
    spec = sum(1 for a, p in zip(yb, pred) if a == 0 and p == 0) / (len(yb) - sum(yb))
    print(f"--- {label} (n={len(rows)}) ---")
    print("expert \\ predicted | " + " | ".join(f"{v:>10}" for v in VERDICTS))
    for expert in CLASSES:
        cells = " | ".join(f"{cm[(expert, v)]:>10}" for v in VERDICTS)
        print(f"{expert:>18} | {cells}")
    print(f"accuracy:          {acc:.3f}")
    print(f"balanced accuracy: {bal_acc:.3f}")
    print(f"AUC good-vs-reject: {auc_good_vs_reject(rows):.3f}")
    print(f"reject called good: {rej_as_good:.1%}")
    print(f"binary gate (P(reject) >= {binary_threshold}): "
          f"accuracy {bin_acc:.3f}, sensitivity {sens:.3f}, "
          f"specificity {spec:.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        default=REPO_ROOT / "validation" / "eyeq_results.csv")
    parser.add_argument("--octa-csv", type=Path,
                        default=REPO_ROOT / "validation" / "socta_test_results.csv",
                        help="sOCTA test-split metrics CSV; reported with "
                             "the OCTA model (use --no-octa to skip)")
    parser.add_argument("--no-octa", action="store_true",
                        help="skip the OCTA validation report")
    parser.add_argument("--bscan-csv", type=Path,
                        default=REPO_ROOT / "validation" / "bscan_results.csv",
                        help="OIMHS B-scan metrics CSV; reported with "
                             "the B-scan model (use --no-bscan to skip)")
    parser.add_argument("--no-bscan", action="store_true",
                        help="skip the B-scan validation report")
    parser.add_argument("--rescore", action="store_true",
                        help="score images again instead of reading the CSV")
    parser.add_argument("--images", type=Path, help="image folder for --rescore")
    parser.add_argument("--manifest", type=Path,
                        help="manifest CSV (file,expert_label) for --rescore")
    args = parser.parse_args(argv)

    if args.rescore:
        if not args.images or not args.manifest:
            parser.error("--rescore needs --images and --manifest")
        rows = rescore(args.images, args.manifest)
    else:
        rows = read_results_csv(args.csv)

    report(rows, "all images")

    # The split the model was trained on: stratified 50/50, seed 42.
    rng = random.Random(42)
    by_class: dict[str, list[dict]] = {c: [] for c in CLASSES}
    for r in rows:
        by_class[r["expert"]].append(r)
    train, test = [], []
    for lst in by_class.values():
        rng.shuffle(lst)
        half = len(lst) // 2
        train += lst[:half]
        test += lst[half:]
    report(train, "train half (model trained here)")
    report(test, "test half (held out)")

    if not args.no_octa and args.octa_csv.exists():
        octa_rows = read_results_csv(args.octa_csv, model=MODEL_OCTA,
                                     verdict_good=OCTA_VERDICT_GOOD,
                                     verdict_acceptable=OCTA_VERDICT_ACCEPTABLE)
        report(octa_rows, "OCTA test split (held out; OCTA model)",
               binary_threshold=OCTA_BINARY_REJECT_THRESHOLD)
        # The fundus model on the same OCTA rows: the saturation it fixes.
        fundus_rows = read_results_csv(args.octa_csv, model=MODEL)
        report(fundus_rows, "OCTA test split (fundus model, for comparison)")

    if not args.no_bscan and args.bscan_csv.exists():
        bscan_rows = read_bscan_csv(args.bscan_csv)
        routed = sum(1 for r in bscan_rows
                     if (r["channel_diff"] < 1.0 and r["row_col_std"] > 2.2)
                     or r["row_col_std"] > 4.0)
        print(f"B-scan routing check: {routed}/{len(bscan_rows)} OIMHS "
              f"images route to the B-scan model")
        btrain, btest = bscan_eye_split(bscan_rows)
        report(btrain, "B-scan train half (model trained here)",
               binary_threshold=BSCAN_BINARY_REJECT_THRESHOLD)
        report(btest, "B-scan test half (held-out eyes)",
               binary_threshold=BSCAN_BINARY_REJECT_THRESHOLD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
