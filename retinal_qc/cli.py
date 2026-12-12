"""Command-line interface: score one image, a folder, or write a report."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .metrics import assess
from .report import write_html_report

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def collect(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            files += sorted(f for f in path.rglob("*")
                            if f.suffix.lower() in IMAGE_EXTS)
        elif path.is_file():
            files.append(path)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="retinal-qc",
        description="Score the quality of fundus / OCTA en-face / "
                    "structural OCT B-scan images.")
    parser.add_argument("paths", nargs="+", help="image file(s) or folder(s)")
    parser.add_argument("--json", dest="json_out", help="write results as JSON")
    parser.add_argument("--csv", dest="csv_out", help="write results as CSV")
    parser.add_argument("--report", help="write an HTML report to this path")
    args = parser.parse_args(argv)

    files = collect(args.paths)
    if not files:
        print("No images found.", file=sys.stderr)
        return 1

    results = []
    for f in files:
        try:
            results.append(assess(str(f)))
        except Exception as exc:  # keep going; report the failure
            print(f"Skipping {f}: {exc}", file=sys.stderr)

    for r in results:
        print(f"{r['overall_score']:6.1f}  {r['verdict']:<10} {r['file']}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2))
    if args.csv_out:
        # B-scan metric columns stay blank for en-face images.
        bscan_keys = ["snr", "noise", "layer_sharpness", "band_contrast",
                      "shadow_fraction", "band_occupancy", "band_position",
                      "band_brightness"]
        with open(args.csv_out, "w", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["file", "modality", "overall_score",
                                "verdict", "brightness", "contrast",
                                "sharpness", "vessel_visibility",
                                "illumination_uniformity"] + bscan_keys)
            writer.writeheader()
            for r in results:
                row = {k: r[k] for k in writer.fieldnames
                       if k in r}
                row.update(r.get("bscan_metrics", {}))
                writer.writerow(row)
    if args.report:
        write_html_report(results, args.report)
        print(f"Report written to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
