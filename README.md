# Retinal Image QC

A fast, dependency-light tool that scores the quality of fundus photographs
and OCT en-face images — before they reach your segmentation or AI model.

It gives every image an **overall score (0–100)** and a verdict
(**good / acceptable / poor**), plus the five metrics behind the score:

| Metric | What it measures |
|---|---|
| Sharpness | Variance of the Laplacian (blur detection) |
| Contrast | Standard deviation of the green channel |
| Vessel visibility | Mean Sobel gradient — how well vessels stand out |
| Illumination uniformity | How evenly light is spread across quadrants |
| Brightness | Distance from the ideal mid-range exposure |

All metrics are computed on the **green channel**, which carries the best
vessel contrast in fundus imaging. Only **NumPy** and **Pillow** are required.

## Install

```bash
pip install retinal-image-qc
# or from source:
pip install .
```

## Use

```bash
# one image
retinal-qc samples/good.png

# a whole folder, with JSON + CSV + an HTML report
retinal-qc data/ --json results.json --csv results.csv --report report.html
```

Example output (the bundled samples are synthetic illustrations, not real
fundus photos — real-image performance is in "Validation" below):

```
  78.3  acceptable samples/good.png
  40.7  poor       samples/blurry.png
  57.1  acceptable samples/dark.png
  58.1  acceptable samples/low_contrast.png
```

## Use it in Python

```python
from retinal_qc import assess

result = assess("fundus.png")
print(result["overall_score"], result["verdict"])
```

## Validation

The score ranges and verdict cut-offs are calibrated against expert
labels, not guessed. On 718 EyePACS fundus photographs with EyeQ expert
labels (462 good / 101 usable / 155 reject), using a stratified 50/50
train/test split (seed 42; thresholds tuned on the train half only):

| | Accuracy | Balanced accuracy | AUC good-vs-reject |
|---|---|---|---|
| Before calibration (heuristic thresholds) | 0.29 | — | 0.88 |
| After calibration, held-out test half (n=360) | 0.57 | 0.57 | 0.88 |

The headline accuracy looks modest because the middle "usable" class
overlaps both neighbours — only 37 of 51 held-out usable images were
called acceptable. What the calibration did fix is the costly error: with
the old thresholds 40% of expert-rejected images were scored "good";
after calibration only 5% are. The tool is a conservative quality gate,
not a diagnosis: it would rather flag a usable image for review than pass
a bad one.

Reproduce it with `python scripts/validate.py` (reads
`validation/eyeq_results.csv`, the per-image results). The images
themselves are not in this repo; `scripts/validate.py` documents how they
were obtained and matched to the labels.

Limitations, stated plainly:

- Calibration is specific to EyePACS-style fundus photographs from one
  camera population. Other cameras, ultra-widefield images, and OCT
  en-face images have not been validated — expect the cut-offs to shift.
- The "usable" class is genuinely hard: experts themselves disagree most
  on borderline images, and five hand-crafted metrics cannot see field
  defects or artefacts the way a human can.
- Scores were validated on 718 images from the first 2,000 EyePACS train
  rows; a larger, multi-camera validation would be needed before clinical
  use.

## Why this exists

Bad images silently poison retinal AI pipelines: a blurry or unevenly lit
fundus photo produces confident-looking but wrong segmentations. Scoring
quality up front lets you re-acquire, exclude, or flag images — and report
exactly how many you excluded and why.

## License

MIT. Contributions welcome.
