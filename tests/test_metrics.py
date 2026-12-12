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
    # The bundled samples are real images (EyePACS fundus photos,
    # FOCTAIR/sOCTA OCTA en-face images and OIMHS structural OCT
    # B-scans), not synthetic illustrations, and their ordering must
    # hold: the clean ones score good, and every degraded one scores
    # poor.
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
    assert scores["octa_good"]["modality"] == "octa"
    assert scores["octa_good"]["verdict"] == "good"
    assert scores["octa_poor"]["modality"] == "octa"
    assert scores["octa_poor"]["verdict"] == "poor"
    assert scores["oct_bscan_good"]["modality"] == "bscan"
    assert scores["oct_bscan_good"]["verdict"] == "good"
    assert scores["oct_bscan_poor"]["modality"] == "bscan"
    assert scores["oct_bscan_poor"]["verdict"] == "poor"
    assert (scores["oct_bscan_good"]["overall_score"]
            > scores["oct_bscan_poor"]["overall_score"])
    for r in scores.values():
        assert 0 <= r["overall_score"] <= 100


def test_octa_model_probabilities_sum_to_one():
    from retinal_qc.metrics import MODEL_OCTA, grade_probabilities

    probs = grade_probabilities(85.0, 57.0, 9000.0, 200.0, 0.85,
                                model=MODEL_OCTA)
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    assert set(probs) == {"good", "usable", "reject"}
    assert all(0.0 <= v <= 1.0 for v in probs.values())


def test_modality_detection():
    from retinal_qc.metrics import detect_modality

    # Grayscale image with OCTA-like vessel contrast -> OCTA.
    assert detect_modality(np.zeros((64, 64, 3), dtype=np.float32),
                           200.0) == "octa"
    # Colour image with fundus-like vessel contrast -> fundus, even
    # when the vessels are strong for a fundus photo.
    rgb = np.zeros((64, 64, 3), dtype=np.float32)
    rgb[:, :, 0] = 120.0
    rgb[:, :, 1] = 60.0
    assert detect_modality(rgb, 25.0) == "fundus"
    # Grayscale image with fundus-like vessel contrast -> fundus
    # (e.g. a red-free fundus photograph).
    assert detect_modality(np.zeros((64, 64, 3), dtype=np.float32),
                           20.0) == "fundus"
    # Grayscale image with a bright horizontal band -> B-scan, even
    # when its vessel visibility is in the OCTA range.
    bscan = np.zeros((256, 256, 3), dtype=np.float32)
    bscan[100:140, :, :] = 180.0
    assert detect_modality(bscan, 120.0) == "bscan"


def test_bscan_model_probabilities_sum_to_one():
    from retinal_qc.metrics import bscan_probabilities

    probs = bscan_probabilities({
        "snr": 3.5, "noise": 26.0, "layer_sharpness": 29.0,
        "band_contrast": 43.0, "shadow_fraction": 0.01,
        "band_occupancy": 0.25, "band_position": 0.37,
        "band_brightness": 133.0,
    })
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    assert set(probs) == {"good", "usable", "reject"}
    assert all(0.0 <= v <= 1.0 for v in probs.values())


def test_bscan_metrics_on_flat_image():
    from retinal_qc.metrics import bscan_metrics

    m = bscan_metrics(np.full((128, 128), 100.0, dtype=np.float32))
    assert m["snr"] == 0.0
    assert m["noise"] == 0.0
    assert m["shadow_fraction"] == 0.0
