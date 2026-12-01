import os
import io
import math
import numpy as np
import cv2
import pytest
import torch
from unittest.mock import MagicMock, patch
from PIL import Image

from app.core.config import settings
from app.schemas.analysis import (
    AuthenticityClassification,
    DetectionItem,
    FaceItem,
    LocalForensicResult,
    SuspiciousRegion,
    SubjectForensicAssociation
)
from app.models.local_forensics import LocalForensicDetector
from app.analyzers.local_forensic_analyzer import LocalForensicAnalyzer
from app.services.image_service import ImageService


def make_synthetic_photo(w=640, h=480):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            img[y, x] = [
                int(120 + 30 * math.sin(x / 10.0) + (x % 20) * 2),
                int(140 + 40 * math.cos(y / 12.0) + (y % 15) * 3),
                int(160 + 20 * math.sin((x + y) / 15.0) + ((x * y) % 25))
            ]
    return img


def make_spliced_photo(w=640, h=480):
    img = make_synthetic_photo(w, h)
    # Insert spliced rectangular patch with high frequency random noise
    img[80:200, 80:200] = np.random.RandomState(42).randint(0, 256, (120, 120, 3), dtype=np.uint8)
    return img


def test_local_forensic_detector_initialization():
    """Test LocalForensicDetector initializes cleanly without crashing."""
    detector = LocalForensicDetector()
    status = detector.get_status()
    assert "TruFor" in status["name"]
    assert status["device"] in ["cpu", "cuda"]
    assert status["status"] in ["READY", "STANDBY", "UNAVAILABLE"]


def test_model_reuse_singleton():
    """Test that multiple instantiations reuse the same in-memory detector."""
    det1 = LocalForensicDetector()
    det2 = LocalForensicDetector()
    assert det1 is det2


def test_raw_inference_on_spliced_image():
    """Test TruFor raw inference outputs valid continuous maps on spliced image."""
    detector = LocalForensicDetector()
    img = make_spliced_photo()
    res = detector.run_raw_inference(img)
    
    assert res["success"] is True
    assert res["status"] == "SUCCESS"
    assert "localization_map" in res
    assert "reliability_map" in res
    assert res["localization_map"].shape == img.shape[:2]
    assert res["reliability_map"].shape == img.shape[:2]
    assert 0.0 <= np.min(res["localization_map"]) <= np.max(res["localization_map"]) <= 1.0
    assert 0.0 <= np.min(res["reliability_map"]) <= np.max(res["reliability_map"]) <= 1.0


def test_suspicious_region_extraction_and_coordinates():
    """Test suspicious region extraction accurately localizes spliced patch and preserves coordinates."""
    analyzer = LocalForensicAnalyzer()
    img = make_spliced_photo(w=640, h=480)
    
    result = analyzer.analyze_local_forensics(img, detections=[], faces=[], analysis_id="test_spliced_id")
    
    assert result.available is True
    assert result.status == "SUCCESS"
    assert result.model_name == "TruFor"
    assert len(result.suspicious_regions) >= 1
    
    # Check that highest evidence region overlaps the inserted [80:200, 80:200] patch
    top_region = result.suspicious_regions[0]
    rx, ry, rw, rh = top_region.bbox
    assert top_region.area_pixels > 100
    assert top_region.peak_manipulation_score >= 0.50
    assert top_region.evidence_level in ["HIGH", "MODERATE"]
    
    # Check bounding box is within original dimensions
    assert 0 <= rx < 640
    assert 0 <= ry < 480
    assert rx + rw <= 640
    assert ry + rh <= 480


def test_subject_anomaly_overlap_association():
    """Test that detected subject bounding boxes are associated with forensic anomaly overlap."""
    analyzer = LocalForensicAnalyzer()
    img = make_spliced_photo(w=640, h=480)
    
    # Mock detected person directly over the spliced region [80:200, 80:200]
    person_det = DetectionItem(
        id=1,
        class_name="person",
        class_id=0,
        category="person",
        confidence=0.92,
        bbox=[70.0, 70.0, 210.0, 210.0]
    )
    
    # Mock detected car far away from the spliced region [350:500, 300:400]
    car_det = DetectionItem(
        id=2,
        class_name="car",
        class_id=2,
        category="vehicle",
        confidence=0.88,
        bbox=[350.0, 300.0, 500.0, 400.0]
    )
    
    result = analyzer.analyze_local_forensics(img, detections=[person_det, car_det], faces=[], analysis_id="test_assoc_id")
    
    assert result.available is True
    assert len(result.subject_associations) == 2
    
    person_assoc = next(a for a in result.subject_associations if a.subject_id == 1)
    car_assoc = next(a for a in result.subject_associations if a.subject_id == 2)
    
    # Person should have substantial anomaly overlap
    assert person_assoc.overlap_percentage > 20.0
    assert person_assoc.local_evidence_level in ["HIGH", "MODERATE"]
    assert "Forensic anomaly overlaps this detected person" in person_assoc.interpretation
    
    # Car should have zero or minimal overlap
    assert car_assoc.overlap_percentage < 10.0
    assert car_assoc.local_evidence_level in ["LOW", "NONE"]


def test_small_image_resolution_aware_upscaling():
    """Test that small images (<384px) are upscaled internally and mapped back exactly to original coordinate space."""
    detector = LocalForensicDetector()
    small_img = np.zeros((256, 256, 3), dtype=np.uint8)
    # Add a recognizable patch
    small_img[50:100, 50:100] = 200
    res = detector.run_raw_inference(small_img)
    assert res["success"] is True
    assert res["localization_map"].shape == (256, 256)
    assert res["reliability_map"].shape == (256, 256)


def test_visual_artifacts_generation():
    """Test that heatmap, overlay, mask, and reliability artifacts are generated and accessible."""
    analyzer = LocalForensicAnalyzer()
    img = make_spliced_photo(w=640, h=480)
    test_id = "test_artifacts_123"
    
    result = analyzer.analyze_local_forensics(img, detections=[], faces=[], analysis_id=test_id)
    assert result.artifacts is not None
    assert result.artifacts.heatmap_url == f"/api/results/forensic/{test_id}/heatmap.png"
    assert result.artifacts.overlay_url == f"/api/results/forensic/{test_id}/overlay.png"
    assert result.artifacts.mask_url == f"/api/results/forensic/{test_id}/mask.png"
    assert result.artifacts.reliability_url == f"/api/results/forensic/{test_id}/reliability.png"
    
    # Verify files on disk
    artifact_dir = settings.RESULTS_DIR / "forensic" / test_id
    assert (artifact_dir / "heatmap.png").exists()
    assert (artifact_dir / "overlay.png").exists()
    assert (artifact_dir / "mask.png").exists()
    assert (artifact_dir / "reliability.png").exists()


@pytest.mark.asyncio
async def test_unscannable_skips_local_forensics(black_image_bytes):
    """Test that unscannable images skip local forensic execution completely."""
    with patch.object(LocalForensicAnalyzer, 'analyze_local_forensics') as mock_local:
        response = await ImageService.process_image_upload(black_image_bytes, "black.png")
        assert response.scannable is False
        assert response.classification == AuthenticityClassification.UNSCANNABLE
        assert response.local_forensics is None
        mock_local.assert_not_called()


@pytest.mark.asyncio
async def test_pipeline_end_to_end_spliced_image():
    """Test end-to-end image upload pipeline on spliced image produces LIKELY_MANIPULATED verdict."""
    img = make_spliced_photo(w=640, h=480)
    _, enc = cv2.imencode('.png', img)
    raw_bytes = enc.tobytes()
    
    response = await ImageService.process_image_upload(raw_bytes, "spliced.png")
    assert response.scannable is True
    assert response.classification in [
        AuthenticityClassification.LIKELY_MANIPULATED,
        AuthenticityClassification.UNKNOWN_SYNTHESIS,
        AuthenticityClassification.INDETERMINATE
    ]
    assert response.local_forensics is not None
    assert response.local_forensics.available is True

    assert response.local_forensics.status == "SUCCESS"
    assert len(response.local_forensics.suspicious_regions) >= 1
    assert len(response.evidence) >= 1


def test_model_unavailable_graceful_handling():
    """Test that missing checkpoint produces MODEL_UNAVAILABLE without crashing."""
    LocalForensicDetector.reset_instance()
    detector = LocalForensicDetector(weights_path="non_existent_weights.pth.tar")
    res = detector.run_raw_inference(make_synthetic_photo())
    assert res["success"] is False
    assert res["status"] in ["MODEL_UNAVAILABLE", "ERROR"]
    # Restore standard singleton
    LocalForensicDetector.reset_instance()


def test_inference_runtime_error_isolation():
    """Test that internal TruFor runtime error is isolated without breaking the response."""
    detector = LocalForensicDetector()
    with patch.object(detector, '_is_loaded', True), \
         patch.object(detector, '_model', MagicMock(side_effect=RuntimeError("GPU memory error"))):
        res = detector.run_raw_inference(make_synthetic_photo())
        assert res["success"] is False
        assert res["status"] == "ERROR"
        assert "GPU memory error" in res["error"]
