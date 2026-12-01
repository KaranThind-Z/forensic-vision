import pytest
import numpy as np
from app.fusion.meta_fusion import MetaFusionClassifier
from app.fusion.meta_features import extract_meta_feature_vector


def test_meta_fusion_classifier_inference():
    clf = MetaFusionClassifier()
    vec = extract_meta_feature_vector(
        gend_score=0.85,
        univfd_score=0.40,
        trufor_score=0.20,
        ftcn_score=0.60,
        mouth_scores=[0.8, 0.9],
        eye_scores=[0.85],
        crf=23.0,
        is_video=True,
        router_tier="HEAVY",
        face_count=1
    )

    prob = clf.predict_proba(vec)
    assert 0.0 <= prob <= 1.0

    contributions = clf.get_feature_contributions(vec)
    assert len(contributions) <= 3
    if contributions:
        assert "name" in contributions[0]
        assert "impact" in contributions[0]


def test_meta_fusion_missing_model_fallback():
    # Pass non-existent path
    fallback_clf = MetaFusionClassifier(model_path="/invalid/non_existent_path.pkl")
    assert fallback_clf.is_loaded is False

    vec = np.zeros(11, dtype=np.float32)
    vec[0] = 0.72  # cal_gend_score

    prob = fallback_clf.predict_proba(vec)
    assert prob == pytest.approx(0.72, abs=1e-5)

