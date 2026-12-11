"""Image-quality metrics for fundus photographs and OCT en-face images.

Only NumPy and Pillow are required. All metrics are computed on the green
channel, which carries the best vessel contrast in fundus imaging.
"""

from __future__ import annotations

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


def _score(value: float, low: float, high: float) -> float:
    """Map a metric to 0-100 between a 'poor' and a 'good' threshold."""
    if value <= low:
        return 0.0
    if value >= high:
        return 100.0
    return 100.0 * (value - low) / (high - low)


def assess(path: str) -> dict:
    """Score one image and return every metric plus a verdict."""
    green = load_green_channel(path)
    brightness = float(green.mean())
    contrast = float(green.std())
    sharp = sharpness(green)
    vessels = vessel_visibility(green)
    uniformity = illumination_uniformity(green)

    # Brightness is best in the middle: too dark or too bright both hurt.
    # The green channel of a fundus photo is naturally darker than a
    # grey-scale photo, so the ideal mean sits around 80, not 110.
    bright_score = 100.0 - min(100.0, abs(brightness - 80.0) * 1.2)

    parts = {
        "sharpness": _score(sharp, 30.0, 400.0),
        "contrast": _score(contrast, 12.0, 45.0),
        "vessel_visibility": _score(vessels, 4.0, 15.0),
        "illumination_uniformity": uniformity * 100.0,
        "brightness": bright_score,
    }
    weights = {"sharpness": 0.30, "contrast": 0.20, "vessel_visibility": 0.25,
               "illumination_uniformity": 0.15, "brightness": 0.10}
    overall = sum(parts[k] * weights[k] for k in parts)
    verdict = "good" if overall >= 70 else ("acceptable" if overall >= 45 else "poor")

    return {
        "file": path,
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "sharpness": round(sharp, 1),
        "vessel_visibility": round(vessels, 2),
        "illumination_uniformity": round(uniformity, 3),
        "scores": {k: round(v, 1) for k, v in parts.items()},
        "overall_score": round(overall, 1),
        "verdict": verdict,
    }
