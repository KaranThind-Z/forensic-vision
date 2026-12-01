"""
Unit tests for LocalizationDetector and Object-Level Manipulation Identification.
"""

import numpy as np
import pytest
from app.models.localization_detector import LocalizationDetector


def test_localization_detector_initialization_and_mask():
    detector = LocalizationDetector.get_instance()
    assert detector.load_model() is True
    
    # Create test synthetic frame
    dummy_img = np.zeros((256, 256, 3), dtype=np.uint8)
    dummy_img[64:192, 64:192] = 128
    
    mask = detector.predict_mask(dummy_img)
    assert isinstance(mask, np.ndarray)
    assert mask.shape == (256, 256)
    assert mask.dtype == np.float32
    assert float(np.min(mask)) >= 0.0
    assert float(np.max(mask)) <= 1.0


def test_object_manipulation_coverage_calculation():
    detector = LocalizationDetector()
    
    # Construct a synthetic 100x100 mask with known region of 1.0s
    mask = np.zeros((100, 100), dtype=np.float32)
    mask[20:60, 20:60] = 1.0  # 40x40 square = 1600 px of 1.0
    
    # Bbox exactly covering the tampered square (40x40)
    bbox_full = [20, 20, 60, 60]
    cov_full = detector.compute_object_coverage(mask, bbox_full)
    assert cov_full == 1.0
    assert detector.categorize_manipulation(cov_full) == "LIKELY MANIPULATED"
    
    # Bbox covering 80x80 (1600/6400 = 0.25 coverage)
    bbox_partial = [0, 0, 80, 80]
    cov_partial = detector.compute_object_coverage(mask, bbox_partial)
    assert pytest.approx(cov_partial, abs=0.01) == 0.25
    assert detector.categorize_manipulation(cov_partial) == "POSSIBLY MANIPULATED"
    
    # Bbox outside the tampered square
    bbox_clean = [70, 70, 95, 95]
    cov_clean = detector.compute_object_coverage(mask, bbox_clean)
    assert cov_clean == 0.0
    assert detector.categorize_manipulation(cov_clean) == "NO EVIDENCE OF MANIPULATION"
