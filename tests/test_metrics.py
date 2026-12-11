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
    # Learned-model cut-offs: good >= 73, acceptable >= 21, else poor.
    assert verdict_for(100.0) == "good"
    assert verdict_for(73.0) == "good"
    assert verdict_for(72.9) == "acceptable"
    assert verdict_for(21.0) == "acceptable"
    assert verdict_for(20.9) == "poor"
    assert verdict_for(0.0) == "poor"


def test_probabilities_sum_to_one():
    from retinal_qc.metrics import grade_probabilities

    probs = grade_probabilities(85.0, 40.0, 20.0, 10.0, 0.85)
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    assert set(probs) == {"good", "usable", "reject"}
    assert all(0.0 <= v <= 1.0 for v in probs.values())


def test_sample_images_ranked_by_quality():
    # The bundled samples are synthetic fundus-like illustrations, not
    # real fundus photos, but their ordering must hold: the clean one
    # scores good, and every degraded one scores poor.
    from pathlib import Path
    samples = Path(__file__).resolve().parent.parent / "samples"
    scores = {p.stem: assess(str(p)) for p in samples.glob("*.png")}
    assert scores["good"]["verdict"] == "good"
    assert scores["good"]["overall_score"] > scores["blurry"]["overall_score"]
    assert scores["good"]["overall_score"] > scores["dark"]["overall_score"]
    assert scores["good"]["overall_score"] > scores["low_contrast"]["overall_score"]
    assert scores["blurry"]["verdict"] == "poor"
    assert scores["dark"]["verdict"] == "poor"
    assert scores["low_contrast"]["verdict"] == "poor"
    for r in scores.values():
        assert 0 <= r["overall_score"] <= 100
