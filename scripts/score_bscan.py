"""Score OIMHS B-scans and dump their raw metrics + labels to CSV.

Used once to build ``validation/bscan_results.csv`` from the OIMHS
dataset (Ye et al., Scientific Data 2023, doi:10.1038/s41597-023-02675-1;
data on Figshare, doi:10.6084/m9.figshare.23508453, CC0). The CSV is
what ``scripts/train_bscan_model.py`` trains on and
``scripts/validate.py`` reports on — the images themselves are not in
this repo.

OIMHS contains 3,859 structural OCT B-scans from 125 eyes of 119
macular-hole patients (Spectralis). Each PNG is 1024x512: the left
half is the original B-scan, the right half is the segmentation
ground truth, so only the left half is scored. ``Quality
Assessment.xlsx`` grades every image on three perspectives — low
signal strength, signal shield (shadowing) and image blur. In the
file, 1 means the defect is present and 0 means absent (the paper
text says the opposite, but 86% of images are 0/0/0 and the
labelled-1 images are visibly noisier, so the file coding is the one
used here). The mapping to this tool's grades is by defect count:
0 defects -> good, 1 -> usable, 2 or 3 -> reject.

    python scripts/score_bscan.py --oimhs-dir /path/to/oimhs \
        --out validation/bscan_results.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from retinal_qc.metrics import (  # noqa: E402
    _row_col_std, bscan_metrics, detect_modality, vessel_visibility,
)

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_quality_xlsx(path: Path) -> list[dict]:
    """Read the OIMHS quality sheet with the standard library only."""
    with zipfile.ZipFile(path) as z:
        shared = []
        root = ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter(
                "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(
            "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row"):
        cells = []
        for c in row.findall("m:c", NS):
            v = c.find("m:v", NS)
            if v is None:
                cells.append(None)
            elif c.get("t") == "s":
                cells.append(shared[int(v.text)])
            else:
                cells.append(float(v.text))
        rows.append(cells)
    header, data = rows[0], rows[1:]
    assert header == ["Eye ID", "Image ID", "Low signal strength",
                      "Signal shield", "Image blur"], header
    return [{"eye": int(r[0]), "image": int(r[1]),
             "low_signal": int(r[2]), "signal_shield": int(r[3]),
             "blur": int(r[4])} for r in data]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oimhs-dir", type=Path, required=True,
                        help="folder with Images/ and Quality Assessment.xlsx")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    labels = read_quality_xlsx(args.oimhs_dir / "Quality Assessment.xlsx")
    rows = []
    for i, lab in enumerate(labels):
        path = args.oimhs_dir / "Images" / str(lab["eye"]) \
            / f"{lab['image']}.png"
        img = Image.open(path).convert("RGB")
        w, h = img.size
        arr = np.asarray(img.crop((0, 0, w // 2, h)), dtype=np.float32)
        green = arr[:, :, 1]
        defects = lab["low_signal"] + lab["signal_shield"] + lab["blur"]
        expert = ("good" if defects == 0
                  else "usable" if defects == 1 else "reject")
        vessels = vessel_visibility(green)
        rows.append({
            "file": f"{lab['eye']}/{lab['image']}.png",
            "eye": lab["eye"],
            "expert_label": expert,
            "defects": defects,
            **{k: round(float(v), 4)
               for k, v in bscan_metrics(green).items()},
            "row_col_std": round(_row_col_std(green), 3),
            "vessel_visibility": round(vessels, 2),
            "channel_diff": round(float(
                np.abs(arr[:, :, 0] - arr[:, :, 1]).mean()
                + np.abs(arr[:, :, 1] - arr[:, :, 2]).mean()), 3),
            "modality": detect_modality(arr, vessels),
        })
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(labels)}", file=sys.stderr)
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    from collections import Counter
    print(f"wrote {len(rows)} rows to {args.out}")
    print("labels:", dict(Counter(r["expert_label"] for r in rows)))
    print("routed modality:", dict(Counter(r["modality"] for r in rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
