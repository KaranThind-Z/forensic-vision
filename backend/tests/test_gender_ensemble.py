import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from app.models.face_analyzer import InsightFaceAnalyzer
from app.schemas.analysis import FaceItem
from app.core.config import settings


def test_gender_ensemble_agreement_high_confidence():
    analyzer = InsightFaceAnalyzer()
    
    # Simulate primary classifier predicting Male with 0.85
    # Simulate secondary classifier predicting Male with 0.95
    with patch.object(analyzer, '_predict_secondary_gender', return_value=("Male", 0.95)):
        display_str, comb_conf, agree, is_abstained, sec_lbl, sec_conf = analyzer._evaluate_gender_ensemble(
            primary_label="Male",
            primary_conf=0.85,
            face_crop=np.zeros((50, 50, 3), dtype=np.uint8)
        )
        assert agree is True
        assert is_abstained is False
        assert comb_conf == pytest.approx(0.90)
        assert display_str == "Male (Appearance-based)"
        assert sec_lbl == "Male"


def test_gender_ensemble_disagreement_abstention():
    analyzer = InsightFaceAnalyzer()
    
    # Primary predicts Male (0.80), secondary predicts Female (0.80) -> Disagreement
    with patch.object(analyzer, '_predict_secondary_gender', return_value=("Female", 0.80)):
        display_str, comb_conf, agree, is_abstained, sec_lbl, sec_conf = analyzer._evaluate_gender_ensemble(
            primary_label="Male",
            primary_conf=0.80,
            face_crop=np.zeros((50, 50, 3), dtype=np.uint8)
        )
        assert agree is False
        assert is_abstained is True
        assert display_str == "Demographics suppressed (low confidence)"


def test_gender_low_confidence_abstention():
    analyzer = InsightFaceAnalyzer()
    
    # Primary predicts Female with low confidence (0.55), secondary unavailable
    with patch.object(analyzer, '_predict_secondary_gender', return_value=(None, None)):
        display_str, comb_conf, agree, is_abstained, sec_lbl, sec_conf = analyzer._evaluate_gender_ensemble(
            primary_label="Female",
            primary_conf=0.55,
            face_crop=np.zeros((50, 50, 3), dtype=np.uint8)
        )
        assert is_abstained is True
        assert comb_conf == 0.55
        assert display_str == "Demographics suppressed (low confidence)"


def test_face_item_demographics_schema():
    face = FaceItem(
        face_id=1,
        confidence=0.92,
        bbox=[10.0, 10.0, 100.0, 100.0],
        approximate_age=32.0,
        age_confidence=0.88,
        appearance_based_gender_estimate="Demographics suppressed (low confidence)",
        gender_confidence=0.62,
        gender_abstention=True,
        gender_ensemble_agreement=False
    )
    assert face.gender_abstention is True
    assert face.gender_confidence == 0.62
    assert "suppressed" in face.appearance_based_gender_estimate
