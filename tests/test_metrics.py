import numpy as np

from retinal_qc.metrics import (
    assess, illumination_uniformity, sharpness, vessel_visibility,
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
