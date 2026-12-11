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

Example output (the bundled samples are real EyePACS fundus
photographs — see "Sample images" below for their source and expert
labels):

```
  99.2  good       samples/good.png
  18.1  poor       samples/blurry.png
   0.0  poor       samples/dark.png
   8.8  poor       samples/low_contrast.png
```

## Use it in Python

```python
from retinal_qc import assess

result = assess("fundus.png")
print(result["overall_score"], result["verdict"])
```

## Validation

The score comes from a small learned model, not from hand-picked
thresholds: a multinomial logistic regression on six features derived
from the five metrics (log sharpness, contrast, log vessel visibility,
illumination uniformity, |brightness − 85|, and raw brightness), L2 = 1.0,
inverse-frequency class weights, trained in NumPy only. The runtime still
needs just NumPy and Pillow, because the learned coefficients are baked
into `retinal_qc/metrics.py` — there is no model file to download. The
0–100 score is 100 × (P(good) + 0.5 × P(usable)), so it reads as "how
likely this image is usable, and how good it is".

On 718 EyePACS fundus photographs with EyeQ expert labels (462 good /
101 usable / 155 reject), using a stratified 50/50 train/test split
(seed 42; the model and its cut-offs were fit on the train half only):

| | Accuracy | Balanced accuracy | AUC good-vs-reject | Reject called good |
|---|---|---|---|---|
| Hand-tuned thresholds (before) | 0.57 | 0.57 | 0.88 | 5.1% |
| Logistic regression, held-out test half (n=360) | 0.71 | 0.71 | 0.97 | 3.8% |

As a binary QC gate (reject vs usable+good, P(reject) ≥ 0.32), the
held-out half gives accuracy 0.90, sensitivity 0.82, specificity 0.93.

The headline accuracy is still modest because the middle "usable" class
overlaps both neighbours — 46 of 51 held-out usable images were called
acceptable. What the model fixed is the ranking: it separates good from
reject far better than the old thresholds (AUC 0.97 vs 0.88), and it
rarely passes a rejected image as good (3.8%).

Reproduce it with `python scripts/validate.py` (reads
`validation/eyeq_results.csv`, the per-image raw metrics) and retrain it
with `python scripts/train_model.py`. The images themselves are not in
this repo; `scripts/validate.py` documents how they were obtained and
matched to the labels.

Limitations, stated plainly:

- The model is specific to EyePACS-style fundus photographs from one
  camera population, and it was trained on only 358 images. Other
  cameras, ultra-widefield images, and OCT en-face images have not been
  validated — expect the cut-offs to shift.
- The "usable" class is genuinely hard: experts themselves disagree most
  on borderline images, and five hand-crafted metrics cannot see field
  defects or artefacts the way a human can.
- Scores were validated on 718 images from the first 2,000 EyePACS train
  rows; a larger, multi-camera validation would be needed before clinical
  use.

## Sample images

The four images in `samples/` are real fundus photographs from the
EyePACS training set of the Kaggle Diabetic Retinopathy Detection
competition (2015), obtained via the `bumbledeep/eyepacs` mirror on
Hugging Face. Each was chosen because the tool's score for it is driven
by the defect its filename names, and its EyeQ expert label agrees with
the verdict:

| Sample | EyePACS image | EyeQ expert label | Score |
|---|---|---|---|
| `samples/good.png` | `1307_left` | good | 99.2 |
| `samples/blurry.png` | `1722_left` | reject | 18.1 |
| `samples/dark.png` | `622_left` | reject | 0.0 |
| `samples/low_contrast.png` | `941_left` | reject | 8.8 |

The photographs are EyePACS images shared for research use through the
Kaggle competition data and its public mirrors; they are reproduced here
only as examples, with their source named above. (An earlier version of
this repo shipped synthetic fundus-like illustrations as samples; those
were replaced with these real photographs.)

## Why this exists

Bad images silently poison retinal AI pipelines: a blurry or unevenly lit
fundus photo produces confident-looking but wrong segmentations. Scoring
quality up front lets you re-acquire, exclude, or flag images — and report
exactly how many you excluded and why.

## License

MIT. Contributions welcome.
