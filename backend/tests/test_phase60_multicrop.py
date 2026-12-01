import numpy as np
import pytest
from unittest.mock import MagicMock

from app.schemas.analysis import FaceItem, DecisionFactor, MediaType
from app.analyzers.content_analyzer import ContentAnalyzer
from app.analyzers.anatomical_crops import extract_anatomical_crops
from app.models.global_forensics import run_gend_multicrop, GlobalForensicDetector
from app.fusion.evidence_fusion import EvidenceFusionEngine


def test_face_item_schema_fields():
    """Verifies FaceItem preserves schema and supports Phase 60 fields."""
    face = FaceItem(
        face_id=1,
        confidence=0.95,
        bbox=[50.0, 50.0, 200.0, 200.0],
        landmarks=[[80.0, 90.0], [170.0, 90.0], [125.0, 130.0], [95.0, 160.0], [155.0, 160.0]],
        multicrop_scores={"full": 0.25, "mouth": 0.85, "eyes": 0.30, "max": 0.85},
        localized_reenactment=True
    )
    assert face.landmarks is not None
    assert len(face.landmarks) == 5
    assert face.localized_reenactment is True
    assert face.multicrop_scores["max"] == 0.85


def test_extract_face_multicrop_shapes_and_geometry():
    """Verifies that ContentAnalyzer and extract_anatomical_crops extract 224x224 crops."""
    mock_img = np.zeros((480, 640, 3), dtype=np.uint8)
    bbox = [100.0, 100.0, 300.0, 300.0]
    landmarks = [
        [150.0, 160.0],  # left eye
        [250.0, 160.0],  # right eye
        [200.0, 210.0],  # nose
        [160.0, 260.0],  # left mouth
        [240.0, 260.0]   # right mouth
    ]

    crops = ContentAnalyzer.extract_face_multicrop(mock_img, bbox, landmarks)
    assert "full" in crops
    assert "mouth" in crops
    assert "eyes" in crops
    assert crops["full"].shape == (224, 224, 3)
    assert crops["mouth"].shape == (224, 224, 3)
    assert crops["eyes"].shape == (224, 224, 3)


def test_extract_face_multicrop_fallback_without_landmarks():
    """Verifies robust fallback when landmarks are absent."""
    mock_img = np.zeros((480, 640, 3), dtype=np.uint8)
    bbox = [50.0, 50.0, 150.0, 150.0]
    crops = ContentAnalyzer.extract_face_multicrop(mock_img, bbox, landmarks=None)
    assert crops["full"].shape == (224, 224, 3)
    assert crops["mouth"].shape == (224, 224, 3)
    assert crops["eyes"].shape == (224, 224, 3)


def test_run_gend_multicrop_aggregation_localized_detection():
    """Verifies that max(full, mouth, eyes) triggers localized flag if delta > 0.20."""
    mock_adapter = MagicMock()
    # Predict image returns 0.25 for full, 0.88 for mouth, 0.30 for eyes
    mock_adapter.predict_image.side_effect = [0.25, 0.88, 0.30]
    mock_adapter.processor = None
    mock_adapter.model = None

    dummy_crops = {
        "full": np.zeros((224, 224, 3), dtype=np.uint8),
        "mouth": np.zeros((224, 224, 3), dtype=np.uint8),
        "eyes": np.zeros((224, 224, 3), dtype=np.uint8),
    }

    res = run_gend_multicrop(dummy_crops, gend_adapter=mock_adapter)
    assert res["full"] == 0.25
    assert res["mouth"] == 0.88
    assert res["eyes"] == 0.30
    assert res["max"] == 0.88
    assert res["score"] == 0.88
    assert res["delta"] == 0.63
    assert res["localized_reenactment"] is True
    assert res["flag"] == "Localized facial reenactment detected."


def test_run_gend_multicrop_aggregation_uniform_scores():
    """Verifies that uniform crop scores do not trigger localized reenactment flag."""
    mock_adapter = MagicMock()
    mock_adapter.predict_image.side_effect = [0.25, 0.30, 0.28]
    mock_adapter.processor = None
    mock_adapter.model = None

    dummy_crops = {
        "full": np.zeros((224, 224, 3), dtype=np.uint8),
        "mouth": np.zeros((224, 224, 3), dtype=np.uint8),
        "eyes": np.zeros((224, 224, 3), dtype=np.uint8),
    }

    res = run_gend_multicrop(dummy_crops, gend_adapter=mock_adapter)
    assert res["max"] == 0.30
    assert res["delta"] == 0.05
    assert res["localized_reenactment"] is False
    assert res["flag"] is None


def test_evidence_fusion_decision_factors_audit_trail():
    """Verifies that localized reenactment is included in Decision Factors audit trail."""
    from app.schemas.analysis import MediaMetadata, QualityMetrics, QualityStatus
    metadata = MediaMetadata(
        filename="test.jpg",
        file_size_bytes=1000,
        media_type=MediaType.IMAGE,
        width=640,
        height=480,
        quality_metrics=QualityMetrics(
            blur_score=50.0,
            brightness=120.0,
            color_variance=60.0,
            is_scannable=True,
            status=QualityStatus.GOOD
        )
    )
    face = FaceItem(
        face_id=1,
        confidence=0.92,
        bbox=[100.0, 100.0, 300.0, 300.0],
        localized_reenactment=True
    )
    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=metadata,
        faces=[face],
        gend_score=0.88,
        localized_reenactment=True
    )
    factor_sources = [df.source for df in report.decision_factors]
    factor_findings = [df.finding for df in report.decision_factors]

    assert "Multi-Crop Facial Forensics" in factor_sources
    assert "Localized facial reenactment detected." in factor_findings
    assert any("Localized facial reenactment detected." in exp for exp in report.explanation)
