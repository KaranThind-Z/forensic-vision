import pytest
import numpy as np
import cv2
import torch
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

from app.core.config import settings
from app.schemas.analysis import AuthenticityClassification, GlobalForensicResult
from app.models.global_forensics import GlobalForensicDetector
from app.analyzers.forensic_analyzer import ForensicAnalyzer
from app.services.image_service import ImageService


def make_test_image(w=400, h=300):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            img[y, x] = [int((x / w) * 255), int((y / h) * 255), 100]
    cv2.putText(img, "GLOBAL TEST", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def test_global_forensic_detector_initialization():
    """Test GlobalForensicDetector initializes cleanly without crashing."""
    detector = GlobalForensicDetector()
    status = detector.get_status()
    assert "UnivFD" in status["name"]
    assert status["device"] in ["cpu", "cuda"]


def test_thresholding_logic():
    """Test thresholding logic correctly maps synthetic probabilities to classifications."""
    detector = GlobalForensicDetector()
    mock_backbone_output = SimpleNamespace(image_embeds=torch.randn(1, 512))

    # Mock forward pass with High Synthetic score
    with patch.object(detector, '_is_loaded', True), \
         patch.object(detector, '_backbone', MagicMock(return_value=mock_backbone_output)), \
         patch.object(detector, '_preprocess_image', return_value=torch.zeros((1, 3, 224, 224))), \
         patch.object(detector, '_fc', return_value=torch.tensor([2.5])):  # sigmoid(2.5) ~ 0.924
        
        result = detector.analyze(make_test_image())
        assert result.available is True
        assert result.classification == AuthenticityClassification.LIKELY_AI_GENERATED
        assert result.synthetic_probability >= 0.65
        assert result.reliability == "HIGH"
        assert result.scope == "WHOLE_IMAGE"

    # Mock forward pass with Low Synthetic score (Authentic)
    with patch.object(detector, '_is_loaded', True), \
         patch.object(detector, '_backbone', MagicMock(return_value=mock_backbone_output)), \
         patch.object(detector, '_preprocess_image', return_value=torch.zeros((1, 3, 224, 224))), \
         patch.object(detector, '_fc', return_value=torch.tensor([-2.5])):  # sigmoid(-2.5) ~ 0.076
        
        result = detector.analyze(make_test_image())
        assert result.available is True
        assert result.classification == AuthenticityClassification.LIKELY_AUTHENTIC
        assert result.synthetic_probability <= 0.35
        assert result.authentic_probability >= 0.65

    # Mock forward pass with Indeterminate score
    with patch.object(detector, '_is_loaded', True), \
         patch.object(detector, '_backbone', MagicMock(return_value=mock_backbone_output)), \
         patch.object(detector, '_preprocess_image', return_value=torch.zeros((1, 3, 224, 224))), \
         patch.object(detector, '_fc', return_value=torch.tensor([0.0])):  # sigmoid(0.0) = 0.5
        
        result = detector.analyze(make_test_image())
        assert result.available is True
        assert result.classification == AuthenticityClassification.INDETERMINATE
        assert 0.35 < result.synthetic_probability < 0.65


def test_model_reuse_singleton():
    """Test that multiple instantiations reuse the same in-memory detector."""
    det1 = GlobalForensicDetector()
    det2 = GlobalForensicDetector()
    assert det1 is det2


@pytest.mark.asyncio
async def test_unscannable_skips_forensics(black_image_bytes):
    """Test that unscannable images skip forensic execution completely."""
    with patch.object(ForensicAnalyzer, 'analyze_image_forensics') as mock_forensics:
        response = await ImageService.process_image_upload(black_image_bytes, "black.png")
        assert response.scannable is False
        assert response.classification == AuthenticityClassification.UNSCANNABLE
        assert response.forensics is None
        mock_forensics.assert_not_called()


@pytest.mark.asyncio
async def test_scannable_image_runs_forensic_pipeline(valid_image_bytes):
    """Test valid image executes forensic analysis and derives top-level classification."""
    response = await ImageService.process_image_upload(valid_image_bytes, "valid.png")
    assert response.scannable is True
    assert response.forensics is not None
    assert response.forensics.available is True
    assert response.classification in [
        AuthenticityClassification.LIKELY_AUTHENTIC,
        AuthenticityClassification.LIKELY_MANIPULATED,
        AuthenticityClassification.LIKELY_AI_GENERATED,
        AuthenticityClassification.UNKNOWN_SYNTHESIS,
        AuthenticityClassification.INDETERMINATE
    ]
    assert response.forensics.scope == "WHOLE_IMAGE"
    assert response.forensics.synthetic_probability >= 0.0
    assert response.forensics.authentic_probability >= 0.0


def test_forensic_runtime_error_handling():
    """Test that an internal forensic error returns structured failure without crashing."""
    detector = GlobalForensicDetector()
    
    with patch.object(detector, '_is_loaded', True), \
         patch.object(detector, '_backbone', MagicMock(side_effect=RuntimeError("CUDA out of memory"))):
        
        result = detector.analyze(make_test_image())
        assert result.available is False
        assert result.classification == AuthenticityClassification.FORENSIC_ANALYSIS_UNAVAILABLE
        assert "Inference runtime error" in result.notes[0]
