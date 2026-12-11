"""Reproduce the EyeQ validation of retinal-image-qc.

Reads the per-image results in ``validation/eyeq_results.csv`` (one row per
image: expert label plus the score this package produced) and reports
agreement with the expert labels: accuracy, balanced accuracy, the
confusion matrix, and the AUC for good-vs-reject. It also repeats the
numbers on the stratified 50/50 train/test split (seed 42) that the
calibration in ``retinal_qc/metrics.py`` was tuned on, so the held-out
figures can be checked without re-running the whole calibration.

With ``--rescore`` it scores the images again from scratch instead of
reading the CSV. That needs the images and a manifest CSV with
``file,expert_label`` columns (expert labels: good / usable / reject):

    python scripts/validate.py --rescore --images /path/to/eyeq --manifest manifest.csv

How the data was obtained (images are not in this repo — they are large
and belong to their original datasets):

* Expert labels: the EyeQ dataset (Fu et al., MICCAI 2019),
  ``Label_EyeQ_train.csv`` from https://github.com/HzFu/EyeQ
  (0 = Good, 1 = Usable, 2 = Reject).
* Images: the EyePACS train photographs those labels refer to, via the
  ``bumbledeep/eyepacs`` mirror on Hugging Face. Its rows are in exactly
  the same order as Kaggle's ``trainLabels.csv`` (verified 100/100 at two
  offsets), which is how each EyeQ filename was matched to its image.
* Sample: the first 2,000 EyePACS train rows, keeping the 718 that have an
  EyeQ train label (462 good / 101 usable / 155 reject).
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

CLASSES = ["good", "usable", "reject"]
VERDICTS = ["good", "acceptable", "poor"]
# EyeQ label -> the verdict this tool should ideally produce.
EXPECTED = {"good": "good", "usable": "acceptable", "reject": "poor"}


def read_results_csv(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "file": r["file"],
                "expert": r["expert_label"],
                "overall": float(r["overall_score"]),
                "verdict": r["verdict"],
            })
    return rows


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


def report(rows: list[dict], label: str) -> None:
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
    print(f"--- {label} (n={len(rows)}) ---")
    print("expert \\ predicted | " + " | ".join(f"{v:>10}" for v in VERDICTS))
    for expert in CLASSES:
        cells = " | ".join(f"{cm[(expert, v)]:>10}" for v in VERDICTS)
        print(f"{expert:>18} | {cells}")
    print(f"accuracy:          {acc:.3f}")
    print(f"balanced accuracy: {bal_acc:.3f}")
    print(f"AUC good-vs-reject: {auc_good_vs_reject(rows):.3f}")
    print(f"reject called good: {rej_as_good:.1%}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        default=REPO_ROOT / "validation" / "eyeq_results.csv")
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

    # The split the calibration was tuned on: stratified 50/50, seed 42.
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
    report(train, "train half (calibration tuned here)")
    report(test, "test half (held out)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
