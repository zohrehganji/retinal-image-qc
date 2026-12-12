# Retinal Image QC

A fast, dependency-light tool that scores the quality of fundus
photographs, OCTA en-face images and structural OCT B-scans — before
they reach your segmentation or AI model.

It gives every image an **overall score (0–100)** and a verdict
(**good / acceptable / poor**), plus the metrics behind the score.
The modality is detected from the image itself.

Fundus and OCTA en-face images use five metrics, computed on the
**green channel**, which carries the best vessel contrast in fundus
imaging:

| Metric | What it measures |
|---|---|
| Sharpness | Variance of the Laplacian (blur detection) |
| Contrast | Standard deviation of the green channel |
| Vessel visibility | Mean Sobel gradient — how well vessels stand out |
| Illumination uniformity | How evenly light is spread across quadrants |
| Brightness | Distance from the ideal mid-range exposure |

Structural OCT B-scans are grayscale cross-sections of the retinal
layers, so they use eight band-based metrics instead. The retinal
band is located from the smoothed row-mean profile; the vitreous
above it is the noise reference:

| Metric | What it measures |
|---|---|
| SNR | (Band mean − vitreous mean) / vitreous std — signal strength |
| Noise | Vitreous std — speckle / noise floor |
| Layer sharpness | Mean vertical gradient of the smoothed image in the band — layer-edge strength (blur lowers it) |
| Band contrast | Std of the smoothed image in the band — layer differentiation |
| Shadow fraction | Fraction of columns with band intensity below 60% of the median — signal shielding / shadowing |
| Band occupancy | Fraction of image height inside the band |
| Band position | Band top as a fraction of image height — clipping / placement |
| Band brightness | Mean intensity inside the band |

Only **NumPy** and **Pillow** are required.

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

Example output (the bundled samples are real images — fundus
photographs from EyePACS, OCTA en-face images from FOCTAIR and sOCTA,
and structural OCT B-scans from OIMHS; see "Sample images" below for
their sources):

```
  99.2  good       samples/good.png
  18.1  poor       samples/blurry.png
   0.0  poor       samples/dark.png
   8.8  poor       samples/low_contrast.png
  96.5  good       samples/octa_good.png
   0.0  poor       samples/octa_poor.png
  94.9  good       samples/oct_bscan_good.png
   1.6  poor       samples/oct_bscan_poor.png
```

## Use it in Python

```python
from retinal_qc import assess

result = assess("fundus.png")
print(result["overall_score"], result["verdict"])
```

## Validation

The score comes from small learned models, not from hand-picked
thresholds: multinomial logistic regressions (inverse-frequency
class weights, trained in NumPy only) on features derived from the
metrics above. The runtime still needs just NumPy and Pillow,
because the learned coefficients are baked into
`retinal_qc/metrics.py` — there is no model file to download. The
0–100 score is 100 × (P(good) + 0.5 × P(usable)), so it reads as "how
likely this image is usable, and how good it is".

There are three models because the modalities barely overlap in
metric range. The tool detects the modality from the image itself:
a structural OCT B-scan is grayscale with its signal concentrated in
a horizontal retinal band (the smoothed row-profile spread is
several times the column-profile spread; median ratio 9.1 across
the 3,859 OIMHS B-scans, vs 0.6–1.7 for en-face samples), OCTA
en-face images are grayscale vessel maps with vessel visibility far
above the fundus range (min ~111 across 3,212 sampled sOCTA images
vs max ~31 across 718 EyeQ fundus photographs), and everything else
is scored as fundus. The B-scan check runs first because B-scan
vessel visibility (31–145 across OIMHS) overlaps the OCTA range.
That rule routes 3,855 of 3,859 OIMHS B-scans to the B-scan model;
the four misses are heavily rotated scans whose black side wedges
break the row/column asymmetry. A grayscale fundus photograph (e.g.
red-free) has neither a horizontal band nor OCTA-like vessel
contrast and is still scored as fundus.

### Fundus

The fundus and OCTA models use six features derived from the five
en-face metrics (log sharpness, contrast, log vessel visibility,
illumination uniformity, |brightness − 85|, and raw brightness),
L2 = 1.0. On 718 EyePACS fundus photographs with EyeQ expert labels
(462 good / 101 usable / 155 reject), using a stratified 50/50
train/test split (seed 42; the model and its cut-offs were fit on
the train half only):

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

### Structural OCT B-scans

The B-scan model was trained on the OIMHS dataset (Ye et al.,
Scientific Data 2023, doi:10.1038/s41597-023-02675-1; Figshare
doi:10.6084/m9.figshare.23508453, CC0): 3,859 structural OCT B-scans
from 125 eyes of 119 macular-hole patients (Spectralis), each graded
by ophthalmologists on low signal strength, signal shield
(shadowing) and image blur. In the label file, 1 means the defect is
present (the paper text says the opposite, but 86% of images are
0/0/0 and the labelled-1 images are visibly noisier, so the file
coding is used). Grades here are by defect count: 0 defects → good
(3,322 images), 1 → usable (455), 2–3 → reject (82).

The split is **by eye**, not by image — B-scans from one eye are
adjacent slices of one volume — stratified by eye defect burden,
50/50, seed 42. Training used 62 eyes (n=1,832); the held-out half
is 63 unseen eyes (n=2,027; 1,752 good / 228 usable / 47 reject).
The model uses ten features from the eight B-scan metrics (log
transforms for the heavy-tailed ones, plus log(band contrast / band
brightness) and log band signal above the vitreous), L2 = 10; both
choices were made by eye-level cross-validation on the training
half only.

| | Accuracy | Balanced accuracy | AUC good-vs-reject | Reject called good |
|---|---|---|---|---|
| B-scan model, held-out eyes (n=2,027) | 0.62 | 0.50 | 0.85 | 6.4% |

As a binary QC gate (reject vs usable+good, P(reject) ≥ 0.26), the
held-out eyes give accuracy 0.79, sensitivity 0.49, specificity
0.80.

Read these numbers plainly. The balanced accuracy (0.50) is modest:
the usable class is heterogeneous (one defect of three different
kinds), the reject class is small (82 of 3,859 images), and quality
varies between eyes more than eight hand-crafted metrics capture.
The headline accuracy (0.62) is below the always-good rate (0.86 of
the held-out images are expert-good) because the verdict cut-offs
are tuned for balanced accuracy, as with the other models — the
point is to catch poor scans, and the model rarely calls a reject
image good (6.4%, 3 of 47). Ranking is its strength (AUC 0.85).

Reproduce it with `python scripts/validate.py` (which reports the
B-scan figures from `validation/bscan_results.csv` and checks the
routing rule on every row) and retrain it with
`python scripts/train_bscan_model.py`. The metrics CSV was built
with `scripts/score_bscan.py` from the public OIMHS download; the
images themselves are not in this repo.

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
  themselves disagree most on borderline images, and hand-crafted
  metrics cannot see field defects or artefacts the way a human can.
- The B-scan model was trained on macular-hole patients only, on one
  device (Spectralis), with defect-count labels rather than holistic
  quality grades, and its reject class is small (82 images). Other
  devices, other diseases and healthy eyes have not been validated.
  Heavily rotated B-scans (4 of 3,859 in OIMHS) are not detected as
  B-scans and get scored by the wrong model; false-colour B-scans
  without a dominant horizontal band are likewise not detected.
- Scores were validated on 718 fundus images from the first 2,000
  EyePACS train rows, on 2,912 sampled sOCTA images and on 3,859
  OIMHS B-scans; a larger, multi-camera validation would be needed
  before clinical use.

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

### B-scan samples

`samples/oct_bscan_good.png` and `samples/oct_bscan_poor.png` are
real structural OCT B-scans from OIMHS (Ye et al., Scientific Data
2023; Figshare doi:10.6084/m9.figshare.23508453, CC0), both from
held-out eyes the B-scan model never trained on. The good sample has
no expert-labelled defect; the poor sample has two (heavy speckle
noise throughout):

| Sample | Source image | Expert label | Score |
|---|---|---|---|
| `samples/oct_bscan_good.png` | OIMHS eye 23, image 13 | good (0 defects) | 94.9 |
| `samples/oct_bscan_poor.png` | OIMHS eye 85, image 25 | reject (2 defects) | 1.6 |

OIMHS PNGs pair the B-scan with its segmentation ground truth side
by side; only the B-scan half is reproduced here, as an example,
with its source named above.

## Why this exists

Bad images silently poison retinal AI pipelines: a blurry fundus
photo, a motion-artefacted OCTA image or a noisy OCT B-scan produces
confident-looking but wrong segmentations. Scoring quality up front
lets you re-acquire, exclude, or flag images — and report exactly
how many you excluded and why.

## License

MIT. Contributions welcome.
