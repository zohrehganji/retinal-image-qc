"""Image-quality metrics for fundus, OCTA en-face and OCT B-scan images.

Only NumPy and Pillow are required. En-face metrics are computed on the
green channel, which carries the best vessel contrast in fundus imaging
(OCTA en-face images are grayscale, so the green channel is the image
itself). Structural OCT B-scans are grayscale cross-sections of the
retinal layers, so they get their own band-based metrics (see
``bscan_metrics``).

Scoring: a multinomial logistic regression trained on the metrics
(see ``MODEL`` / ``MODEL_OCTA`` / ``MODEL_BSCAN`` below). The model
outputs a probability for each expert grade (good / usable / reject);
the 0-100 score is ``100 * (P(good) + 0.5 * P(usable))``, so it stays
interpretable as "how likely this image is usable, and how good it
is". Three models are shipped because the modalities barely overlap
in metric range: fundus photographs use ``MODEL`` (trained on EyeQ
labels), OCTA en-face images use ``MODEL_OCTA`` (trained on sOCTA
labels), and structural OCT B-scans use ``MODEL_BSCAN`` (trained on
OIMHS quality labels). The modality is detected from the image itself
(see ``detect_modality``). Verdict cut-offs were tuned on the training
data for balanced accuracy (see ``validation/`` and the "Validation"
section in README.md).
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image


def load_green_channel(path: str) -> np.ndarray:
    """Load an image and return its green channel as float32."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    return arr[:, :, 1]


def _convolve2d(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Small 2-D convolution (valid region, edge-padded)."""
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(a, ((ph, ph), (pw, pw)), mode="edge")
    out = np.zeros_like(a)
    for i in range(kh):
        for j in range(kw):
            out += k[i, j] * padded[i:i + a.shape[0], j:j + a.shape[1]]
    return out


def sharpness(green: np.ndarray) -> float:
    """Variance of the Laplacian; higher means a sharper image."""
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    return float(_convolve2d(green, lap).var())


def vessel_visibility(green: np.ndarray) -> float:
    """Mean Sobel gradient magnitude; higher means vessels stand out more."""
    sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    gx = _convolve2d(green, sx)
    gy = _convolve2d(green, sy)
    return float(np.sqrt(gx ** 2 + gy ** 2).mean())


def illumination_uniformity(green: np.ndarray) -> float:
    """1 - (spread of quadrant means / overall mean); 1 is perfectly even."""
    h, w = green.shape
    quadrants = [
        green[:h // 2, :w // 2], green[:h // 2, w // 2:],
        green[h // 2:, :w // 2], green[h // 2:, w // 2:],
    ]
    means = np.array([q.mean() for q in quadrants])
    overall = green.mean()
    if overall <= 0:
        return 0.0
    return float(max(0.0, 1.0 - means.std() / overall))


def _box_blur(a: np.ndarray, k: int = 9) -> np.ndarray:
    """Separable k×k box blur (edge-padded); suppresses OCT speckle."""
    def blur_axis(x: np.ndarray, axis: int) -> np.ndarray:
        pad = k // 2
        pads = [(pad, pad) if i == axis else (0, 0) for i in range(2)]
        xp = np.pad(x, pads, mode="edge")
        c = np.cumsum(xp, axis=axis, dtype=np.float64)
        c = np.pad(c, [(1, 0) if i == axis else (0, 0) for i in range(2)])
        hi: list = [slice(None)] * 2
        lo: list = [slice(None)] * 2
        hi[axis] = slice(k, None)
        lo[axis] = slice(None, -k)
        return ((c[tuple(hi)] - c[tuple(lo)]) / k).astype(np.float32)

    return blur_axis(blur_axis(a, 0), 1)


def _row_col_std(green: np.ndarray) -> float:
    """Row-profile spread / column-profile spread of the smoothed image.

    A structural OCT B-scan concentrates its signal in a horizontal
    retinal band, so its row means vary far more than its column means
    (median ratio 9.1 across the 3,859 OIMHS B-scans). En-face images
    (fundus, OCTA) have no such band and sit near 1. Smoothing first
    is essential: raw OCT speckle is isotropic and hides the band.
    """
    s = _box_blur(green, 9)
    row_std = float(s.mean(axis=1).std())
    col_std = float(s.mean(axis=0).std())
    if row_std <= 0:
        return 0.0
    if col_std <= 0:  # perfectly uniform columns: extreme band
        return 999.0
    return row_std / col_std


def bscan_metrics(green: np.ndarray) -> dict:
    """Quality metrics for a structural OCT B-scan (grayscale).

    The retinal band is located from the smoothed row-mean profile
    (rows at or above halfway between the profile's 20th percentile
    and its peak); the vitreous region above the band provides the
    noise reference. Metrics:

    - ``snr``: (band mean - vitreous mean) / vitreous std. Signal
      strength; low values mean a weak, noisy scan.
    - ``noise``: vitreous std. Speckle / noise floor; high values
      mean little frame averaging or low signal.
    - ``layer_sharpness``: mean vertical gradient of the smoothed
      image inside the band. Layer-edge strength; blur lowers it
      (smoothing first so speckle does not inflate it).
    - ``band_contrast``: std of the smoothed image inside the band.
      How well the layers differentiate.
    - ``shadow_fraction``: fraction of columns whose band intensity
      is below 60% of the median column. Signal shielding /
      shadowing dropout.
    - ``band_occupancy``: fraction of image height inside the band.
    - ``band_position``: band top as a fraction of image height;
      extremes mean the band is clipped or badly placed.
    - ``band_brightness``: mean intensity inside the band.
    """
    s = _box_blur(green, 9)
    prof = s.mean(axis=1)
    base = float(np.percentile(prof, 20))
    peak = float(prof.max())
    thr = base + 0.5 * (peak - base)
    band_rows = np.where(prof >= thr)[0]
    top, bot = int(band_rows.min()), int(band_rows.max())
    band_g = green[top:bot + 1]
    band_s = s[top:bot + 1]
    if top >= 10:
        vit = green[:top - 2]
    else:  # band clipped at the top: use the darkest rows as reference
        vit = green[np.argsort(prof)[:max(8, len(prof) // 10)]]
    sy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    col_band = band_s.mean(axis=0)
    med_col = float(np.median(col_band))
    return {
        "snr": float((band_g.mean() - vit.mean())
                     / max(float(vit.std()), 1e-6)),
        "noise": float(vit.std()),
        "layer_sharpness": float(
            np.abs(_convolve2d(s, sy))[top:bot + 1].mean()),
        "band_contrast": float(band_s.std()),
        "shadow_fraction": float((col_band < 0.6 * med_col).mean())
        if med_col > 0 else 0.0,
        "band_occupancy": (bot - top + 1) / green.shape[0],
        "band_position": top / green.shape[0],
        "band_brightness": float(band_g.mean()),
    }


# Learned model, trained on 718 EyePACS fundus photographs with EyeQ
# expert labels (462 good / 101 usable / 155 reject). Training used a
# stratified 50/50 split (seed 42); the coefficients below come from the
# train half only (n=358), so the held-out figures in README.md describe
# exactly this model. Features are the five metrics, with log transforms
# for the heavy-tailed ones; raw brightness is included alongside
# |brightness - 85| so the model can learn asymmetric over/underexposure
# effects. Multinomial logistic regression, L2 = 1.0, inverse-frequency
# class weights, trained by gradient descent in NumPy (see
# scripts/train_model.py for the training code). No new runtime dependency:
# the coefficients are baked in as constants.
#
# Held-out test half (n=360): accuracy 0.706, balanced accuracy 0.711,
# AUC good-vs-reject 0.969, reject-called-good 3.8% (vs 0.569 / 0.572 /
# 0.883 / 5.1% for the previous hand-tuned thresholds). As a binary QC
# gate (reject vs usable+good, P(reject) >= 0.32): accuracy 0.903,
# sensitivity 0.821, specificity 0.926.
# These numbers are specific to EyePACS-style fundus photographs; other
# cameras may need re-training. OCTA en-face images are scored by
# MODEL_OCTA below, never by this model (it saturates on them).
MODEL = {
    # Feature order: log sharpness, contrast, log vessel visibility,
    # illumination uniformity, |brightness - 85|, brightness.
    "feature_mean": [3.080066, 41.322626, 2.455948, 0.869606, 23.28352,
                     73.143855],
    "feature_scale": [0.871388, 12.184472, 0.363203, 0.08397, 17.599453,
                      26.670112],
    # coef[feature][class], classes in order good / usable / reject.
    "coef": [
        [-0.149556, -0.25019, 0.399746],
        [0.37166, -0.260561, -0.111099],
        [1.563626, 0.05818, -1.621807],
        [0.748487, 0.067948, -0.816435],
        [-0.335573, 0.020197, 0.315376],
        [-1.042014, 0.31782, 0.724195],
    ],
    "intercept": [0.222409, 0.438441, -0.66085],
}
# Verdict cut-offs on the 0-100 score, tuned on the train half for
# balanced accuracy. The "acceptable" band is deliberately wide: expert
# "usable" images overlap both neighbours, and for a quality gate the
# costly error is calling a reject image "good".
VERDICT_GOOD = 73.0
VERDICT_ACCEPTABLE = 21.0
# Binary QC gate: call an image "reject" when P(reject) >= this.
BINARY_REJECT_THRESHOLD = 0.32


# OCTA model, trained on 1,500 sOCTA 3x3 mm images with expert labels
# (500 outstanding / 500 gradable / 500 ungradable; Wang et al.,
# arXiv:2107.10476; Zenodo 10.5281/zenodo.5075429, CC BY 4.0). Same
# recipe as the fundus model (multinomial logistic regression on the
# same six features, L2 = 1.0, inverse-frequency class weights, NumPy
# only; see scripts/train_oct_model.py). The fundus model saturates on
# OCTA images — 99.9% of 2,912 sampled sOCTA images score exactly
# 100.0 under it, including every ungradable one — because OCTA metric
# values sit far outside the fundus training range (vessel visibility
# ~110-235 here vs ~5-31 for fundus; sharpness ~2,500-16,000 vs ~2-170).
#
# Held-out sOCTA test split (n=1,412; the dataset's own test images,
# 412 outstanding / 500 gradable / 500 ungradable): accuracy 0.667,
# balanced accuracy 0.676, AUC good-vs-reject 0.946, reject-called-good
# 7.8% (vs 0.292 / 0.333 / ~1.0 / 100% for the fundus model on the same
# images — it calls every OCTA image good). As a binary QC gate
# (ungradable vs gradable+outstanding, P(reject) >= 0.28): accuracy
# 0.778, sensitivity 0.826, specificity 0.752. A single combined model
# trained on fundus + OCTA together was tried and was worse on both
# modalities (fundus test 0.619 / 0.494 / 0.829; OCTA test 0.552 /
# 0.549 / 0.865), so the two models stay separate.
MODEL_OCTA = {
    # Feature order: log sharpness, contrast, log vessel visibility,
    # illumination uniformity, |brightness - 85|, brightness.
    "feature_mean": [9.059691, 57.424733, 5.348309, 0.862877, 13.865533,
                     85.479133],
    "feature_scale": [0.528694, 10.509031, 0.227308, 0.075725, 7.878634,
                      15.940399],
    # coef[feature][class], classes in order good / usable / reject.
    "coef": [
        [-1.74498, 0.296689, 1.448291],
        [-1.351633, 0.170768, 1.180865],
        [4.413642, -0.378043, -4.0356],
        [0.214584, -0.042565, -0.172019],
        [-0.029734, 0.014185, 0.01555],
        [-1.4555, 0.058981, 1.39652],
    ],
    "intercept": [-0.613493, 0.530151, 0.083341],
}
# Verdict cut-offs for the OCTA model (tuned on the sOCTA train split).
OCTA_VERDICT_GOOD = 65.0
OCTA_VERDICT_ACCEPTABLE = 27.0
# Binary QC gate for OCTA: call an image "reject" when P(reject) >= this.
OCTA_BINARY_REJECT_THRESHOLD = 0.28


# B-scan model, trained on 1,832 OIMHS structural OCT B-scans from 62
# eyes (1,570 good / 227 usable / 35 reject by defect count; Ye et
# al., Scientific Data 2023; Figshare 10.6084/m9.figshare.23508453,
# CC0). Same recipe as the fundus model (multinomial logistic
# regression, inverse-frequency class weights, NumPy only; see
# scripts/train_bscan_model.py) with two deviations chosen by
# eye-level cross-validation on the training half: L2 = 10 and two
# derived features (see _bscan_features). The split is by eye, not by
# image — B-scans from one eye are adjacent slices of one volume — so
# the held-out figures are on 63 unseen eyes (n=2,027): accuracy
# 0.620, balanced accuracy 0.498, AUC good-vs-reject 0.848,
# reject-called-good 6.4%. As a binary QC gate (reject vs
# usable+good, P(reject) >= 0.26): accuracy 0.795, sensitivity
# 0.489, specificity 0.802. The balanced accuracy is modest: the
# labels are defect-presence counts from a macular-hole-only cohort,
# the reject class is small (82 of 3,859 images), and quality varies
# between eyes more than these metrics capture. Ranking (AUC) and
# rarely calling a reject image good are what the model does well.
MODEL_BSCAN = {
    # Feature order: log snr, log noise, log layer sharpness,
    # log band contrast, shadow fraction, band occupancy,
    # band position, band brightness,
    # log(band contrast / band brightness), log(snr * noise).
    "feature_mean": [1.262651, 3.223779, 3.357374, 3.776372, 0.013134,
                     0.263359, 0.372985, 130.950823, -1.094625, 4.48643],
    "feature_scale": [0.425757, 0.327679, 0.140686, 0.112978, 0.024946,
                      0.056868, 0.088374, 11.156181, 0.188452, 0.149271],
    # coef[feature][class], classes in order good / usable / reject.
    "coef": [
        [0.289198, 0.053525, -0.342723],
        [0.005978, -0.078064, 0.072087],
        [0.254881, -0.080193, -0.174688],
        [-0.698304, -0.270478, 0.968782],
        [-0.191829, 0.043943, 0.147886],
        [-0.099637, 0.140321, -0.040684],
        [0.09756, 0.490747, -0.588306],
        [-1.194408, -0.181242, 1.375649],
        [0.3248, -0.092982, -0.231818],
        [0.837984, -0.018699, -0.819284],
    ],
    "intercept": [0.879757, 0.572343, -1.4521],
}
# Verdict cut-offs for the B-scan model (tuned on the training eyes).
BSCAN_VERDICT_GOOD = 70.0
BSCAN_VERDICT_ACCEPTABLE = 42.0
# Binary QC gate for B-scans: call an image "reject" when
# P(reject) >= this.
BSCAN_BINARY_REJECT_THRESHOLD = 0.26


def _bscan_features(m: dict) -> np.ndarray:
    """Ten model features from the B-scan metrics (log heavy tails).

    The last two are derived: log(band_contrast / band_brightness)
    (layer contrast relative to band brightness) and
    log(snr * noise) = log(band signal above the vitreous level).
    Both were chosen by eye-level cross-validation on the training
    half (see scripts/train_bscan_model.py).
    """
    return np.array([
        math.log(max(m["snr"], 0.01)),
        math.log(max(m["noise"], 1e-6)),
        math.log(max(m["layer_sharpness"], 1e-6)),
        math.log(max(m["band_contrast"], 1e-6)),
        m["shadow_fraction"],
        m["band_occupancy"],
        m["band_position"],
        m["band_brightness"],
        math.log(max(m["band_contrast"]
                     / max(m["band_brightness"], 1.0), 1e-6)),
        math.log(max(m["snr"], 0.01) * max(m["noise"], 1e-6)),
    ], dtype=np.float64)


def _features(brightness: float, contrast: float, sharp: float,
              vessels: float, uniformity: float) -> np.ndarray:
    return np.array([
        math.log(max(sharp, 1e-6)),
        contrast,
        math.log(max(vessels, 1e-6)),
        uniformity,
        abs(brightness - 85.0),
        brightness,
    ], dtype=np.float64)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def grade_probabilities(brightness: float, contrast: float, sharp: float,
                        vessels: float, uniformity: float,
                        model: dict | None = None) -> dict:
    """P(good), P(usable), P(reject) for one image's five metrics.

    ``model`` is ``MODEL`` (fundus) by default; pass ``MODEL_OCTA`` for
    OCTA en-face images.
    """
    model = MODEL if model is None else model
    x = (_features(brightness, contrast, sharp, vessels, uniformity)
         - np.array(model["feature_mean"])) / np.array(model["feature_scale"])
    coef = np.array(model["coef"])
    logits = x @ coef + np.array(model["intercept"])
    p = _softmax(logits)
    return {"good": float(p[0]), "usable": float(p[1]),
            "reject": float(p[2])}


def score_from_metrics(brightness: float, contrast: float, sharp: float,
                       vessels: float, uniformity: float,
                       model: dict | None = None,
                       verdict_good: float | None = None,
                       verdict_acceptable: float | None = None) -> dict:
    """Overall 0-100 score, probabilities and verdict from five metrics.

    Defaults score with the fundus model and its cut-offs; pass
    ``MODEL_OCTA`` with ``OCTA_VERDICT_GOOD`` / ``OCTA_VERDICT_ACCEPTABLE``
    for OCTA en-face images.
    """
    model = MODEL if model is None else model
    probs = grade_probabilities(brightness, contrast, sharp, vessels,
                                uniformity, model=model)
    overall = 100.0 * (probs["good"] + 0.5 * probs["usable"])
    if verdict_good is None:
        verdict_good = (OCTA_VERDICT_GOOD if model is MODEL_OCTA
                        else VERDICT_GOOD)
    if verdict_acceptable is None:
        verdict_acceptable = (OCTA_VERDICT_ACCEPTABLE if model is MODEL_OCTA
                              else VERDICT_ACCEPTABLE)
    return {
        "overall_score": round(overall, 1),
        "probabilities": {k: round(v, 3) for k, v in probs.items()},
        "verdict": verdict_for(overall, verdict_good, verdict_acceptable),
    }


def bscan_probabilities(m: dict) -> dict:
    """P(good), P(usable), P(reject) for one B-scan's metrics dict."""
    x = (_bscan_features(m) - np.array(MODEL_BSCAN["feature_mean"])) \
        / np.array(MODEL_BSCAN["feature_scale"])
    logits = x @ np.array(MODEL_BSCAN["coef"]) \
        + np.array(MODEL_BSCAN["intercept"])
    p = _softmax(logits)
    return {"good": float(p[0]), "usable": float(p[1]),
            "reject": float(p[2])}


def score_bscan(m: dict) -> dict:
    """Overall 0-100 score, probabilities and verdict for a B-scan."""
    probs = bscan_probabilities(m)
    overall = 100.0 * (probs["good"] + 0.5 * probs["usable"])
    return {
        "overall_score": round(overall, 1),
        "probabilities": {k: round(v, 3) for k, v in probs.items()},
        "verdict": verdict_for(overall, BSCAN_VERDICT_GOOD,
                               BSCAN_VERDICT_ACCEPTABLE),
    }


def verdict_for(overall: float, good_cutoff: float = VERDICT_GOOD,
                acceptable_cutoff: float = VERDICT_ACCEPTABLE) -> str:
    """Verdict for an overall 0-100 score."""
    if overall >= good_cutoff:
        return "good"
    if overall >= acceptable_cutoff:
        return "acceptable"
    return "poor"


def detect_modality(rgb: np.ndarray, vessel_visibility: float) -> str:
    """Return "bscan", "octa" or "fundus" for an image.

    Structural OCT B-scans are grayscale with their signal concentrated
    in a horizontal retinal band: the smoothed row-profile spread is
    several times the column-profile spread (median 9.1 across the
    3,859 OIMHS B-scans; en-face samples sit at 0.6-1.7). An image
    counts as a B-scan when it is grayscale with a clear horizontal
    band (ratio > 2.2), or when the band is so dominant (ratio > 4)
    that colour annotations on the scan cannot hide it. That rule
    routes 3,855 of 3,859 OIMHS B-scans correctly; the four misses
    are heavily rotated scans whose black side wedges break the
    row/column asymmetry. OCTA en-face images are grayscale vessel
    maps (R = G = B) with vessel visibility far above the fundus
    range (min ~111 across 3,212 sampled sOCTA images vs max ~31
    across 718 EyeQ fundus photographs), so an image counts as OCTA
    when it is grayscale with clearly OCTA-like vessel contrast, or
    when its vessel visibility is far beyond anything a fundus photo
    reaches. The B-scan check runs first: B-scan vessel visibility
    (31-145 across OIMHS) overlaps the OCTA range. A grayscale fundus
    photograph (e.g. red-free) has neither a horizontal band nor
    OCTA-like vessel contrast and is still scored as fundus; a
    colourised OCTA image is still caught by the vessel rule.
    False-colour B-scans without a dominant band are not detected
    (they route to fundus).
    """
    arr = np.asarray(rgb, dtype=np.float32)
    channel_diff = float(
        np.abs(arr[:, :, 0] - arr[:, :, 1]).mean()
        + np.abs(arr[:, :, 1] - arr[:, :, 2]).mean())
    grayscale = channel_diff < 1.0
    row_col = _row_col_std(arr[:, :, 1])
    if (grayscale and row_col > 2.2) or row_col > 4.0:
        return "bscan"
    if (grayscale and vessel_visibility > 60.0) or vessel_visibility > 100.0:
        return "octa"
    return "fundus"


def assess(path: str) -> dict:
    """Score one image and return every metric plus a verdict."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    green = arr[:, :, 1]
    brightness = float(green.mean())
    contrast = float(green.std())
    sharp = sharpness(green)
    vessels = vessel_visibility(green)
    uniformity = illumination_uniformity(green)

    modality = detect_modality(arr, vessels)
    result = {
        "file": path,
        "modality": modality,
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "sharpness": round(sharp, 1),
        "vessel_visibility": round(vessels, 2),
        "illumination_uniformity": round(uniformity, 3),
    }
    if modality == "bscan":
        # The five en-face metrics above are kept for a uniform result
        # shape but do not drive the B-scan score; bscan_metrics does.
        bm = bscan_metrics(green)
        scored = score_bscan(bm)
        result["bscan_metrics"] = {
            k: round(float(v), 4) for k, v in bm.items()}
    elif modality == "octa":
        scored = score_from_metrics(brightness, contrast, sharp, vessels,
                                    uniformity, model=MODEL_OCTA,
                                    verdict_good=OCTA_VERDICT_GOOD,
                                    verdict_acceptable=OCTA_VERDICT_ACCEPTABLE)
    else:
        scored = score_from_metrics(brightness, contrast, sharp, vessels,
                                    uniformity)
    result["probabilities"] = scored["probabilities"]
    result["overall_score"] = scored["overall_score"]
    result["verdict"] = scored["verdict"]
    return result
