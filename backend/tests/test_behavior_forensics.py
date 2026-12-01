"""
Unit tests for BehavioralForensicDetector (temporal facial dynamics & physiological consistency).
"""

import numpy as np
import pytest
from app.models.behavior_forensics import BehavioralForensicDetector
from evaluation.leakage_guards import assert_model_deterministic


def test_behavior_forensics_ear_and_mar_math():
    # Construct synthetic 68 landmark array
    lm = np.zeros((68, 3), dtype=np.float32)
    # Left eye: [36, 37, 38, 39, 40, 41]
    lm[36] = [10.0, 50.0, 0.0]
    lm[37] = [20.0, 45.0, 0.0]
    lm[38] = [30.0, 45.0, 0.0]
    lm[39] = [40.0, 50.0, 0.0]
    lm[40] = [30.0, 55.0, 0.0]
    lm[41] = [20.0, 55.0, 0.0]

    ear = BehavioralForensicDetector.compute_ear(lm[36:42])
    assert 0.10 <= ear <= 0.60

    # Mouth: [48..67]
    lm[48] = [20.0, 80.0, 0.0] # left corner
    lm[54] = [60.0, 80.0, 0.0] # right corner
    lm[51] = [40.0, 75.0, 0.0] # top lip
    lm[57] = [40.0, 85.0, 0.0] # bottom lip

    mar = BehavioralForensicDetector.compute_mar(lm[48:68])
    assert 0.05 <= mar <= 0.80


def test_behavior_forensics_synthetic_blink_count():
    detector = BehavioralForensicDetector()

    # Synthetic EAR signal with 2 distinct blinks over 50 frames (2.0s at 25fps)
    ears = np.full(50, 0.28, dtype=np.float64)
    # Blink 1 at frame 10..12
    ears[10:13] = 0.12
    # Blink 2 at frame 30..32
    ears[30:33] = 0.13

    # Create dummy frame data with custom ears
    frame_data = []
    for ear in ears:
        frame_data.append({
            "yaw": 0.0, "pitch": 0.0, "roll": 0.0,
            "avg_ear": ear, "left_ear": ear, "right_ear": ear,
            "mar": 0.15, "gaze_x": 0.0, "gaze_y": 0.0, "iod": 50.0
        })

    # Test feature computation directly
    detector.extract_frame_features = lambda f: frame_data.pop(0) if frame_data else None

    dummy_frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(50)]
    feats = detector.extract_video_features(dummy_frames, fps=25.0)

    # 2 blinks in 2 seconds = 60 blinks/min
    assert feats["valid_frames_count"] == 50
    assert abs(feats["blink_rate_per_min"] - 60.0) < 5.0
    assert feats["lip_audio_offset_ms"] is None


def test_behavior_forensics_anomaly_score_range():
    feats = {
        "blink_rate_per_min": 20.0, # Normal
        "blink_duration_std": 0.08, # Normal
        "head_pose_jitter_std": 0.04, # Normal
        "gaze_variance": 0.012, # Normal
        "micro_expression_speed": 0.025, # Normal
        "asymmetry_score": 0.015, # Normal
        "valid_frames_count": 20
    }
    score_normal = BehavioralForensicDetector.compute_anomaly_score(feats)
    assert 0.01 <= score_normal <= 0.30

    feats_anomalous = {
        "blink_rate_per_min": 85.0, # High anomaly
        "blink_duration_std": 0.40,
        "head_pose_jitter_std": 0.25,
        "gaze_variance": 0.15,
        "micro_expression_speed": 0.20,
        "asymmetry_score": 0.10,
        "valid_frames_count": 20
    }
    score_anom = BehavioralForensicDetector.compute_anomaly_score(feats_anomalous)
    assert score_anom > score_normal
    assert score_anom >= 0.70


def test_behavior_forensics_determinism():
    detector = BehavioralForensicDetector()
    feats = {
        "blink_rate_per_min": 35.0,
        "blink_duration_std": 0.12,
        "head_pose_jitter_std": 0.08,
        "gaze_variance": 0.025,
        "micro_expression_speed": 0.04,
        "asymmetry_score": 0.03,
        "valid_frames_count": 15
    }

    assert assert_model_deterministic(detector.compute_anomaly_score, feats, n_repeats=3) is True
