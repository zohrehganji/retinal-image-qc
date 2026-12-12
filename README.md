# Retinal Image QC

A fast, dependency-light tool that scores the quality of fundus photographs
and OCTA en-face images — before they reach your segmentation or AI model.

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

Example output (the bundled samples are real photographs — fundus
images from EyePACS and OCTA en-face images from FOCTAIR and sOCTA; see
"Sample images" below for their sources):

```
  99.2  good       samples/good.png
  18.1  poor       samples/blurry.png
   0.0  poor       samples/dark.png
   8.8  poor       samples/low_contrast.png
  96.5  good       samples/octa_good.png
   0.0  poor       samples/octa_poor.png
```

## Use it in Python

```python
from retinal_qc import assess

result = assess("fundus.png")
print(result["overall_score"], result["verdict"])
```

## Validation

The score comes from small learned models, not from hand-picked
thresholds: multinomial logistic regressions on six features derived
from the five metrics (log sharpness, contrast, log vessel visibility,
illumination uniformity, |brightness − 85|, and raw brightness), L2 = 1.0,
inverse-frequency class weights, trained in NumPy only. The runtime still
needs just NumPy and Pillow, because the learned coefficients are baked
into `retinal_qc/metrics.py` — there is no model file to download. The
0–100 score is 100 × (P(good) + 0.5 × P(usable)), so it reads as "how
likely this image is usable, and how good it is".

There are two models because the two modalities barely overlap in metric
range. The tool detects the modality from the image itself: OCTA
en-face images are grayscale vessel maps (R = G = B) with vessel
visibility far above the fundus range (min ~111 across 3,212 sampled
sOCTA images vs max ~31 across 718 EyeQ fundus photographs), so an
image counts as OCTA when it is grayscale with clearly OCTA-like
vessel contrast, or when its vessel visibility is far beyond anything
a fundus photo reaches. A grayscale fundus photograph (e.g. red-free)
has fundus-like vessel visibility and is still scored as fundus.

### Fundus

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

### OCTA

The fundus model does **not** transfer to OCTA: on 2,912 sampled sOCTA
images it scores 99.9% of them exactly 100.0 "good", including every
ungradable one (accuracy 0.29, AUC 0.50 — chance). So OCTA images get
their own model, trained on 1,500 sOCTA 3×3 mm images with expert
labels (500 outstanding / 500 gradable / 500 ungradable; Wang et al.,
arXiv:2107.10476; Zenodo 10.5281/zenodo.5075429, CC BY 4.0), using the
dataset's own train/test split. On the held-out sOCTA test split
(n=1,412; 412 outstanding / 500 gradable / 500 ungradable):

| | Accuracy | Balanced accuracy | AUC good-vs-reject | Reject called good |
|---|---|---|---|---|
| Fundus model on OCTA (before) | 0.29 | 0.33 | 0.50 | 100% |
| OCTA model, held-out test split | 0.67 | 0.68 | 0.95 | 7.8% |

As a binary QC gate (ungradable vs gradable+outstanding,
P(reject) ≥ 0.28), the held-out split gives accuracy 0.78,
sensitivity 0.83, specificity 0.75.

A single combined model trained on fundus + OCTA together was tried
and was worse on both modalities (fundus test 0.62 / 0.49 / 0.83;
OCTA test 0.55 / 0.55 / 0.87), so the two models stay separate.

Reproduce it with `python scripts/validate.py` (which also reports the
OCTA figures from `validation/socta_test_results.csv`) and retrain it
with `python scripts/train_oct_model.py`. The OCTA metrics CSVs were
built with `scripts/score_octa.py` from a 500-per-class sample of the
sOCTA train split and the corresponding test-split sample (seed 42);
`scripts/validate.py` documents the sources and the class mapping
(folder 0 = ungradable, 1 = gradable, 2 = outstanding).

Limitations, stated plainly:

- The fundus model is specific to EyePACS-style fundus photographs from
  one camera population, and it was trained on only 358 images. Other
  cameras and ultra-widefield images have not been validated — expect
  the cut-offs to shift.
- The OCTA model was trained on 3×3 mm sOCTA images only. On a 300-
  image sample of 6×6 mm sOCTA test images it keeps its ranking
  (AUC 0.90) but its accuracy drops to 0.54 and its binary-gate
  sensitivity to 0.63 — 6×6 mm images should be treated as
  weakly validated.
- The "usable" / "gradable" middle class is genuinely hard: experts
  themselves disagree most on borderline images, and five hand-crafted
  metrics cannot see field defects or artefacts the way a human can.
- **Structural OCT is not covered.** The tool scores fundus photographs
  and OCTA en-face images only. Structural OCT (B-scans and structural
  en-face projections) has not been validated and is not supported —
  do not use it for B-scans.
- Scores were validated on 718 fundus images from the first 2,000
  EyePACS train rows and on 2,912 sampled sOCTA images; a larger,
  multi-camera validation would be needed before clinical use.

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

### OCTA samples

`samples/octa_good.png` is a real en-face OCT angiography (OCTA) image
of the superficial capillary plexus (3 × 3 mm), from a healthy eye with
no artifacts:

| Sample | Source image | Score |
|---|---|---|
| `samples/octa_good.png` | FOCTAIR, patient 2, `FINAL 3X3 SUPERF SANO` | 96.5 |

FOCTAIR (Fluorescein angiography and OCT angiography dataset for
retinal image registration) is openly available on Zenodo
(doi:10.5281/zenodo.24341396, CC BY-NC 4.0). The image is reproduced
here only as an example, with its source named above.

`samples/octa_poor.png` is a real sOCTA 3×3 mm image labelled
ungradable by the dataset's expert annotators, showing a visible
motion artifact (a horizontal band shift across the upper part of the
image):

| Sample | Source image | Score |
|---|---|---|
| `samples/octa_poor.png` | sOCTA-3x3-10k test split, `0/128.png` (ungradable) | 0.0 |

sOCTA-3x3-10k is part of OCTA-25K-IQA-SEG (Wang et al.,
arXiv:2107.10476), Zenodo 10.5281/zenodo.5075429, CC BY 4.0. Unlike
the earlier version of this repo — where no real OCTA image scored
low under the fundus-only model, so no poor OCTA sample could be
shipped honestly — the poor sample above scores 0.0 under the new
OCTA model.

## Why this exists

Bad images silently poison retinal AI pipelines: a blurry or unevenly lit
fundus photo produces confident-looking but wrong segmentations. Scoring
quality up front lets you re-acquire, exclude, or flag images — and report
exactly how many you excluded and why.

## License

MIT. Contributions welcome.
