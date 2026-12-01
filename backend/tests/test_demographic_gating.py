import pytest
import numpy as np
from app.models.face_analyzer import InsightFaceAnalyzer
from app.schemas.analysis import FaceItem, AuthenticityClassification, AnalysisResponse, MediaMetadata, MediaType


def test_face_item_demographic_confidence_schema():
    face = FaceItem(
        face_id=1,
        confidence=0.95,
        bbox=[10.0, 10.0, 100.0, 100.0],
        approximate_age=28.5,
        age_confidence=0.85,
        appearance_based_gender_estimate="Male (Appearance-based)",
        gender_confidence=0.92,
        associated_person_id=1,
        face_quality=0.95
    )
    assert face.gender_confidence == 0.92
    assert face.age_confidence == 0.85
    assert 0.0 <= face.gender_confidence <= 1.0
    assert 0.0 <= face.age_confidence <= 1.0


def test_face_analyzer_demographic_estimation():
    analyzer = InsightFaceAnalyzer()
    # Create synthetic image with dummy face crop (128x128)
    dummy_img = np.random.randint(50, 200, (200, 200, 3), dtype=np.uint8)
    bbox = [20.0, 20.0, 150.0, 150.0]

    age, age_conf, gender, gender_conf = analyzer._estimate_demographics(dummy_img, bbox)
    # If ONNX model is loaded, age/gender conf should be float or None if model missing
    if gender != "Unspecified (Appearance-based)":
        assert gender_conf is not None
        assert 0.0 <= gender_conf <= 1.0
        assert age_conf is not None
        assert 0.0 <= age_conf <= 1.0


def test_ood_gated_analysis_state():
    face = FaceItem(
        face_id=1,
        confidence=0.95,
        bbox=[10.0, 10.0, 100.0, 100.0],
        approximate_age=30.0,
        age_confidence=0.65,  # Low confidence
        appearance_based_gender_estimate="Female (Appearance-based)",
        gender_confidence=0.55  # Low confidence
    )
    
    # Assert low-confidence flags
    assert face.age_confidence < 0.70
    assert face.gender_confidence < 0.70

    response = AnalysisResponse(
        status="success",
        media_type=MediaType.IMAGE,
        scannable=True,
        classification=AuthenticityClassification.UNKNOWN_SYNTHESIS,
        message="OOD safety gated",
        metadata=MediaMetadata(filename="test.jpg", file_size_bytes=1000, media_type=MediaType.IMAGE),
        faces=[face],
        ood_status="unknown_synthesis"
    )
    assert response.ood_status == "unknown_synthesis"
    assert response.classification == AuthenticityClassification.UNKNOWN_SYNTHESIS
