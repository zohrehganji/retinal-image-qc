"""Image-quality metrics for fundus photographs and OCT en-face images.

Only NumPy and Pillow are required. All metrics are computed on the green
channel, which carries the best vessel contrast in fundus imaging.

Scoring: a multinomial logistic regression trained on the five metrics
(see ``MODEL`` below). The model outputs a probability for each expert
grade (good / usable / reject); the 0-100 score is
``100 * (P(good) + 0.5 * P(usable))``, so it stays interpretable as "how
likely this image is usable, and how good it is". Verdict cut-offs were
tuned on the training half for balanced accuracy (see ``validation/`` and
the "Validation" section in README.md).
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
# cameras or OCT en-face images may need re-training.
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
                        vessels: float, uniformity: float) -> dict:
    """P(good), P(usable), P(reject) for one image's five metrics."""
    x = (_features(brightness, contrast, sharp, vessels, uniformity)
         - np.array(MODEL["feature_mean"])) / np.array(MODEL["feature_scale"])
    coef = np.array(MODEL["coef"])
    logits = x @ coef + np.array(MODEL["intercept"])
    p = _softmax(logits)
    return {"good": float(p[0]), "usable": float(p[1]),
            "reject": float(p[2])}


def score_from_metrics(brightness: float, contrast: float, sharp: float,
                       vessels: float, uniformity: float) -> dict:
    """Overall 0-100 score, probabilities and verdict from five metrics."""
    probs = grade_probabilities(brightness, contrast, sharp, vessels,
                                uniformity)
    overall = 100.0 * (probs["good"] + 0.5 * probs["usable"])
    return {
        "overall_score": round(overall, 1),
        "probabilities": {k: round(v, 3) for k, v in probs.items()},
        "verdict": verdict_for(overall),
    }


def verdict_for(overall: float) -> str:
    """Verdict for an overall 0-100 score."""
    if overall >= VERDICT_GOOD:
        return "good"
    if overall >= VERDICT_ACCEPTABLE:
        return "acceptable"
    return "poor"


def assess(path: str) -> dict:
    """Score one image and return every metric plus a verdict."""
    green = load_green_channel(path)
    brightness = float(green.mean())
    contrast = float(green.std())
    sharp = sharpness(green)
    vessels = vessel_visibility(green)
    uniformity = illumination_uniformity(green)

    scored = score_from_metrics(brightness, contrast, sharp, vessels,
                                uniformity)
    return {
        "file": path,
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "sharpness": round(sharp, 1),
        "vessel_visibility": round(vessels, 2),
        "illumination_uniformity": round(uniformity, 3),
        "probabilities": scored["probabilities"],
        "overall_score": scored["overall_score"],
        "verdict": scored["verdict"],
    }
