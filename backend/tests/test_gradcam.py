"""
Unit tests for XceptionNet Grad-CAM explainability module (Phase 29).
Verifies:
1. Heatmap generation & shape matching.
2. Value range constraints in [0, 1].
3. Determinism across multiple executions.
4. High-contrast overlay generation and disk persistence.
"""

import os
import numpy as np
import pytest
import torch
from pathlib import Path

from app.explainability.gradcam import XceptionGradCAM
from app.models.xception_detector import XceptionNet, XceptionDetector
from app.core.config import settings


@pytest.fixture
def xception_detector():
    detector = XceptionDetector()
    detector.load_model()
    return detector


def test_gradcam_heatmap_shape_and_bounds(xception_detector):
    """Verify Grad-CAM produces a valid 2D heatmap with values in [0, 1]."""
    gradcam = XceptionGradCAM(xception_detector.model)

    # Synthetic 299x299 RGB test image
    np.random.seed(42)
    test_img = np.random.randint(0, 255, (299, 299, 3), dtype=np.uint8)

    heatmap, latency_ms = gradcam.generate_heatmap(test_img, target_class=1)

    assert heatmap is not None
    assert isinstance(heatmap, np.ndarray)
    assert heatmap.ndim == 2
    assert heatmap.min() >= 0.0 - 1e-6
    assert heatmap.max() <= 1.0 + 1e-6
    assert latency_ms > 0.0

    gradcam.remove_hooks()


def test_gradcam_determinism(xception_detector):
    """Verify two consecutive runs on the exact same input yield identical heatmaps within 1e-5."""
    gradcam = XceptionGradCAM(xception_detector.model)

    np.random.seed(123)
    test_img = np.random.randint(0, 255, (299, 299, 3), dtype=np.uint8)

    heatmap1, _ = gradcam.generate_heatmap(test_img, target_class=1)
    heatmap2, _ = gradcam.generate_heatmap(test_img, target_class=1)

    diff = np.abs(heatmap1 - heatmap2)
    assert np.max(diff) < 1e-5, f"Grad-CAM is non-deterministic: max diff = {np.max(diff)}"

    gradcam.remove_hooks()


def test_gradcam_overlay_creation_and_persistence(xception_detector, tmp_path):
    """Verify overlay blending and PNG disk persistence."""
    gradcam = XceptionGradCAM(xception_detector.model)

    test_img = np.full((320, 480, 3), 128, dtype=np.uint8)
    heatmap, _ = gradcam.generate_heatmap(test_img, target_class=1)

    overlay = XceptionGradCAM.create_overlay(test_img, heatmap, alpha=0.55, beta=0.45)

    assert overlay is not None
    assert overlay.shape == test_img.shape
    assert overlay.dtype == np.uint8

    out_file = tmp_path / "test_gradcam_overlay.png"
    saved_path = XceptionGradCAM.save_overlay(overlay, out_file)

    assert Path(saved_path).exists()
    assert Path(saved_path).stat().st_size > 0

    gradcam.remove_hooks()
