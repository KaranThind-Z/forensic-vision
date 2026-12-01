import pytest
import numpy as np
from app.fusion.meta_features import extract_meta_feature_vector, FEATURE_NAMES, FEATURE_NAMES_5D


def test_meta_feature_vector_shape_and_types():
    vec = extract_meta_feature_vector(
        gend_score=0.75,
        univfd_score=0.40,
        trufor_score=0.60,
        ftcn_score=0.70,
        frequency_score=0.80,
        mouth_scores=[0.5, 0.7, 0.9],
        eye_scores=[0.8, 0.85],
        crf=23.0,
        is_video=True,
        router_tier="HEAVY",
        face_count=2
    )
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (12,)
    assert len(FEATURE_NAMES) == 12
    assert vec.dtype == np.float32

    # Check bounds
    assert 0.0 <= vec[0] <= 1.0  # cal_gend
    assert 0.0 <= vec[1] <= 1.0  # cal_univfd
    assert 0.0 <= vec[2] <= 1.0  # cal_trufor
    assert 0.0 <= vec[3] <= 1.0  # cal_ftcn
    assert 0.0 <= vec[4] <= 1.0  # cal_frequency
    assert vec[9] == 1.0         # is_video
    assert vec[10] == 2.0        # router_tier HEAVY
    assert vec[11] == 2.0        # face_count


def test_meta_feature_missing_values_safe_defaults():
    # Calling with all None / missing values
    vec = extract_meta_feature_vector()
    assert vec.shape == (12,)
    assert not np.isnan(vec).any()
    assert not np.isinf(vec).any()

    # 5D Clean vector
    vec_5d = extract_meta_feature_vector(clean_5d=True)
    assert vec_5d.shape == (5,)
    assert len(FEATURE_NAMES_5D) == 5

