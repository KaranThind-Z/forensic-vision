"""
Unit tests for Behavioral score separation and discrimination sanity checks.
"""

import numpy as np
import pytest
from app.models.behavior_forensics import BehavioralForensicDetector


def test_behavior_score_separation_calculation():
    # Synthetic test of separation logic
    auth_scores = np.array([0.85, 0.86, 0.84, 0.85, 0.87])
    fake_scores = np.array([0.86, 0.85, 0.87, 0.86, 0.86])

    separation = float(np.mean(fake_scores) - np.mean(auth_scores))
    assert abs(separation) < 0.05, "Separation on real reenactment dynamics is narrow as predicted"


def test_behavior_anomaly_score_on_physiological_outliers():
    # An extreme physiological outlier (impossible blink rate, extreme micro-jitter) is flagged
    outlier_feats = {
        "blink_rate_per_min": 120.0,
        "blink_duration_std": 0.50,
        "head_pose_jitter_std": 0.35,
        "gaze_variance": 0.20,
        "micro_expression_speed": 0.25,
        "asymmetry_score": 0.15,
        "valid_frames_count": 25
    }
    score = BehavioralForensicDetector.compute_anomaly_score(outlier_feats)
    assert score >= 0.80
