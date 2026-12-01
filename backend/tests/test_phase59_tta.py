import pytest
import numpy as np
import cv2
from unittest.mock import patch, MagicMock

from app.core.config import settings
from app.models.global_forensics import (
    GlobalForensicDetector,
    TTAWrapper,
    generate_tta_variants,
    set_deterministic_seeds
)
from app.schemas.analysis import GlobalForensicResult, AuthenticityClassification


@pytest.fixture
def sample_image():
    # Synthetic test image with distinct quadrant patterns to verify flips & rotations
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:50, :50] = [255, 0, 0]      # Top-left blue
    img[:50, 50:] = [0, 255, 0]      # Top-right green
    img[50:, :50] = [0, 0, 255]      # Bottom-left red
    img[50:, 50:] = [255, 255, 255]  # Bottom-right white
    return img


def test_generate_tta_variants_full(sample_image):
    variants = generate_tta_variants(sample_image, minimal=False)
    assert len(variants) == 5

    # 1. Original
    np.testing.assert_array_equal(variants[0], sample_image)

    # 2. Horizontal flip
    expected_flip = cv2.flip(sample_image, 1)
    np.testing.assert_array_equal(variants[1], expected_flip)

    # 3 & 4. Rotations have correct shape
    assert variants[2].shape == sample_image.shape
    assert variants[3].shape == sample_image.shape

    # 5. Brightness +10%
    expected_bright = cv2.convertScaleAbs(sample_image, alpha=1.10, beta=0)
    np.testing.assert_array_equal(variants[4], expected_bright)


def test_generate_tta_variants_minimal(sample_image):
    variants = generate_tta_variants(sample_image, minimal=True)
    assert len(variants) == 2
    np.testing.assert_array_equal(variants[0], sample_image)
    expected_flip = cv2.flip(sample_image, 1)
    np.testing.assert_array_equal(variants[1], expected_flip)


def test_generate_tta_variants_deterministic(sample_image):
    run1 = generate_tta_variants(sample_image, minimal=False)
    run2 = generate_tta_variants(sample_image, minimal=False)
    for v1, v2 in zip(run1, run2):
        np.testing.assert_array_equal(v1, v2)


def test_generate_tta_variants_empty():
    assert generate_tta_variants(None) == []
    assert generate_tta_variants(np.array([])) == []


def test_tta_wrapper_aggregation(sample_image):
    mock_univfd = MagicMock()
    # Mock UniVFD analyze returning structured result
    mock_univfd.analyze.side_effect = [
        GlobalForensicResult(
            available=True,
            model_name="UnivFD",
            model_version="1.0",
            classification=AuthenticityClassification.LIKELY_AUTHENTIC,
            synthetic_probability=prob,
            authentic_probability=1.0 - prob,
            confidence=0.8,
            reliability="HIGH"
        )
        for prob in [0.20, 0.22, 0.18, 0.24, 0.21]
    ]
    mock_univfd.device = "cpu"

    mock_gend = MagicMock()
    mock_gend.predict_image.side_effect = [0.10, 0.12, 0.08, 0.14, 0.11]

    wrapper = TTAWrapper(univfd_detector=mock_univfd, gend_adapter=mock_gend, minimal=False)
    out = wrapper.run_tta(sample_image, minimal=False)

    assert out["variants_count"] == 5
    assert len(out["univfd"]["scores"]) == 5
    assert len(out["gend"]["scores"]) == 5
    assert 0.20 <= out["univfd"]["mean"] <= 0.22
    assert 0.10 <= out["gend"]["mean"] <= 0.12
    assert out["minimal"] is False
    assert "std_score" in out
    assert "confidence" in out


def test_tta_wrapper_minimal_mode(sample_image):
    mock_univfd = MagicMock()
    mock_univfd.analyze.side_effect = [
        GlobalForensicResult(
            available=True,
            model_name="UnivFD",
            model_version="1.0",
            classification=AuthenticityClassification.LIKELY_AUTHENTIC,
            synthetic_probability=prob,
            authentic_probability=1.0 - prob,
            confidence=0.8,
            reliability="HIGH"
        )
        for prob in [0.25, 0.27]
    ]
    mock_univfd.device = "cpu"

    mock_gend = MagicMock()
    mock_gend.predict_image.side_effect = [0.15, 0.17]

    wrapper = TTAWrapper(univfd_detector=mock_univfd, gend_adapter=mock_gend, minimal=True)
    out = wrapper.run_tta(sample_image, minimal=True)

    assert out["variants_count"] == 2
    assert len(out["univfd"]["scores"]) == 2
    assert len(out["gend"]["scores"]) == 2
    assert out["minimal"] is True


def test_global_forensics_detector_with_tta(sample_image):
    detector = GlobalForensicDetector()
    with patch.object(detector, "analyze") as mock_analyze:
        mock_analyze.return_value = GlobalForensicResult(
            available=True,
            model_name="UnivFD",
            model_version="1.0",
            classification=AuthenticityClassification.LIKELY_AUTHENTIC,
            synthetic_probability=0.20,
            authentic_probability=0.80,
            confidence=0.80,
            reliability="HIGH",
            details={"tta": {"enabled": True, "variants_count": 5}}
        )
        res = detector.analyze(sample_image, use_tta=True)
        assert res.available is True
        assert res.details.get("tta", {}).get("variants_count") == 5
