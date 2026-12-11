import numpy as np
from PIL import Image

from retinal_qc.metrics import (
    assess, illumination_uniformity, sharpness, verdict_for,
    vessel_visibility,
)


def _flat_green(value=120.0):
    return np.full((64, 64), value, dtype=np.float32)


def test_flat_image_scores_poor():
    img = _flat_green()
    assert sharpness(img) == 0.0
    assert vessel_visibility(img) == 0.0
    assert illumination_uniformity(img) == 1.0


def test_edges_raise_sharpness_and_vessels():
    img = _flat_green()
    img[:, 32:] = 200.0
    assert sharpness(img) > 0
    assert vessel_visibility(img) > 0


def test_assess_returns_verdict(tmp_path):
    from PIL import Image
    p = tmp_path / "good.png"
    rng = np.random.default_rng(0)
    arr = np.clip(rng.normal(110, 40, (128, 128, 3)), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(p)
    result = assess(str(p))
    assert result["verdict"] in {"good", "acceptable", "poor"}
    assert 0 <= result["overall_score"] <= 100


def test_verdict_cutoffs():
    # Calibrated cut-offs: good >= 87, acceptable >= 56, else poor.
    assert verdict_for(100.0) == "good"
    assert verdict_for(87.0) == "good"
    assert verdict_for(86.9) == "acceptable"
    assert verdict_for(56.0) == "acceptable"
    assert verdict_for(55.9) == "poor"
    assert verdict_for(0.0) == "poor"


def test_sample_images_ranked_by_quality():
    # The bundled samples are synthetic illustrations, not real fundus
    # photos, but their ordering must hold: the clean one scores above
    # the degraded ones, and the blurry one scores poor.
    from pathlib import Path
    samples = Path(__file__).resolve().parent.parent / "samples"
    scores = {p.stem: assess(str(p)) for p in samples.glob("*.png")}
    assert scores["good"]["overall_score"] > scores["blurry"]["overall_score"]
    assert scores["good"]["overall_score"] > scores["dark"]["overall_score"]
    assert scores["good"]["overall_score"] > scores["low_contrast"]["overall_score"]
    assert scores["blurry"]["verdict"] == "poor"
    for r in scores.values():
        assert 0 <= r["overall_score"] <= 100
