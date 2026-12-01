"""
Unit tests for WarpForensicDetector (Geometric Warping & Blending Boundary Detector).
"""

import numpy as np
import pytest
from app.models.warp_forensics import WarpForensicDetector
from evaluation.leakage_guards import assert_model_deterministic


def test_warp_forensics_boundary_energy_extraction():
    # Synthetic face crop with a high-pass boundary edge
    face_img = np.full((120, 120, 3), 128, dtype=np.uint8)
    # Add a high-contrast boundary edge along inner face
    face_img[40:80, 40:80] = 220

    # Synthetic 68 landmarks forming a 2D polygon
    lm3d = np.zeros((68, 3), dtype=np.float32)
    angles = np.linspace(0, 2 * np.pi, 41, endpoint=False)
    lm3d[27:68, 0] = 60 + 20 * np.cos(angles)
    lm3d[27:68, 1] = 60 + 20 * np.sin(angles)
    bbox = np.array([0, 0, 120, 120], dtype=np.float32)

    ratio = WarpForensicDetector.extract_boundary_energy(face_img, lm3d, bbox)
    assert ratio > 0.0, "Boundary energy ratio should be positive"
    assert isinstance(ratio, float)


def test_warp_forensics_anomaly_score():
    normal_feats = {
        "mouth_jerk_std": 0.015,
        "eyes_jerk_std": 0.010,
        "inner_outer_sync": 0.85,
        "warping_spike_count": 0,
        "mean_boundary_ratio": 1.05,
        "max_boundary_ratio": 1.15,
        "jaw_curvature_var": 0.005,
        "deformation_discrepancy": 0.015,
        "valid_frames_count": 20
    }
    score_norm = WarpForensicDetector.compute_anomaly_score(normal_feats)
    assert 0.01 <= score_norm <= 0.35

    anomalous_feats = {
        "mouth_jerk_std": 0.120,
        "eyes_jerk_std": 0.080,
        "inner_outer_sync": -0.40,
        "warping_spike_count": 8,
        "mean_boundary_ratio": 2.20,
        "max_boundary_ratio": 3.10,
        "jaw_curvature_var": 0.045,
        "deformation_discrepancy": 0.095,
        "valid_frames_count": 20
    }
    score_anom = WarpForensicDetector.compute_anomaly_score(anomalous_feats)
    assert score_anom > score_norm
    assert score_anom >= 0.70


def test_warp_forensics_determinism():
    detector = WarpForensicDetector()
    feats = {
        "mouth_jerk_std": 0.035,
        "eyes_jerk_std": 0.020,
        "inner_outer_sync": 0.45,
        "warping_spike_count": 2,
        "mean_boundary_ratio": 1.35,
        "max_boundary_ratio": 1.65,
        "jaw_curvature_var": 0.012,
        "deformation_discrepancy": 0.032,
        "valid_frames_count": 15
    }
    assert assert_model_deterministic(detector.compute_anomaly_score, feats, n_repeats=3) is True
