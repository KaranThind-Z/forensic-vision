import pytest
import numpy as np
from app.fusion.meta_fusion import MetaFusionClassifier


def test_meta_fusion_shap_detector_contributions_differ_per_sample():
    classifier = MetaFusionClassifier()

    # Input 1: High Xception fake, Low GenD/TruFor
    vec_xception_dominant = np.array([0.1, 0.1, 0.95])
    contrib_1 = classifier.compute_detector_contributions(vec_xception_dominant)

    # Input 2: High GenD AI image, Low Xception/TruFor
    vec_gend_dominant = np.array([0.95, 0.1, 0.1])
    contrib_2 = classifier.compute_detector_contributions(vec_gend_dominant)

    # 1. Assert keys exist
    assert "xception" in contrib_1
    assert "gend" in contrib_1
    assert "trufor" in contrib_1

    # 2. Assert sum to ~1.0
    sum_1 = sum(contrib_1.values())
    sum_2 = sum(contrib_2.values())
    assert pytest.approx(sum_1, abs=1e-2) == 1.0
    assert pytest.approx(sum_2, abs=1e-2) == 1.0

    # 3. Assert contributions differ across samples (not static)
    assert contrib_1["xception"] != contrib_2["xception"]
    assert contrib_1["gend"] != contrib_2["gend"]
    assert contrib_1["xception"] > contrib_2["xception"]
    assert contrib_2["gend"] > contrib_1["gend"]
