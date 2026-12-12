"""Score OCTA images and dump their raw metrics + expert labels to CSV.

Used once to build ``validation/socta_results.csv`` from a sample of the
sOCTA dataset (Wang et al., arXiv:2107.10476; Zenodo 10.5281/zenodo.5075429,
CC BY 4.0). The CSV is what ``scripts/train_oct_model.py`` trains on and
``scripts/validate.py`` reports on — the images themselves are not in
this repo.

The manifest CSV has ``file,expert_label`` columns (expert labels: good /
usable / reject). The images are scored with the package's metric code
only; the model that produced the verdict is irrelevant here because the
CSV keeps the raw metrics.

    python scripts/score_octa.py --images /path/to/socta/sample \\
        --manifest manifest.csv --out validation/socta_results.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from retinal_qc.metrics import assess  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="CSV with file,expert_label columns")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    with open(args.manifest, newline="") as fh:
        manifest = list(csv.DictReader(fh))
    for r in manifest:
        try:
            result = assess(str(args.images / r["file"]))
        except Exception as exc:  # keep going; report the failure
            print(f"Skipping {r['file']}: {exc}", file=sys.stderr)
            continue
        rows.append({
            "file": r["file"], "expert_label": r["expert_label"],
            "brightness": result["brightness"],
            "contrast": result["contrast"],
            "sharpness": result["sharpness"],
            "vessel_visibility": result["vessel_visibility"],
            "illumination_uniformity": result["illumination_uniformity"],
        })
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
