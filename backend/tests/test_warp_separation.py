"""
Unit tests for Warp Forensic Score Separation and Stop Gate 3.1 Verification.
"""

import json
import os
import numpy as np
import pytest
from app.models.warp_forensics import WarpForensicDetector


def test_warp_separation_sanity_check():
    summary_path = os.path.join("backend", "evaluation", "results", "phase_18_warp_eval_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            data = json.load(f)
        assert data["separation"] < 0.05, "Separation on C23 compressed videos is below discriminative threshold"
        assert data["warp_standalone_auc_heldout"] < 0.60, "Standalone AUC is below promotion threshold"
        assert data["promoted"] is False


def test_warp_anomaly_score_on_extreme_geometric_shearing():
    # Extreme synthetic deformation is flagged
    sheared_feats = {
        "mouth_jerk_std": 0.25,
        "eyes_jerk_std": 0.18,
        "inner_outer_sync": -0.80,
        "warping_spike_count": 12,
        "mean_boundary_ratio": 3.50,
        "max_boundary_ratio": 4.80,
        "jaw_curvature_var": 0.08,
        "deformation_discrepancy": 0.15,
        "valid_frames_count": 20
    }
    score = WarpForensicDetector.compute_anomaly_score(sheared_feats)
    assert score >= 0.80
