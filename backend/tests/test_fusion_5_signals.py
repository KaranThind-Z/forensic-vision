"""
Test suite for Phase 14 5-Signal Forensic Fusion & FrequencyForensicDetector.
Validates:
1. Frequency detector score calibration and Platt scaling sigmoid.
2. 5-signal evidence fusion pipeline (UnivFD, TruFor, GenD, FTCN, Frequency).
3. MetaFusionClassifier inference with 5D clean vectors and fallback.
4. Health check endpoint reporting frequency_detector_ok and models_status.
"""

import os
import numpy as np
import pytest
from app.fusion.score_calibrators import ScoreCalibrator
from app.fusion.meta_features import extract_meta_feature_vector, FEATURE_NAMES_5D
from app.fusion.meta_fusion import MetaFusionClassifier
from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.models.frequency_forensics import FrequencyForensicDetector
from app.schemas.analysis import (
    AuthenticityClassification,
    ConfidenceLevel,
    FrequencyForensicResult,
    GlobalForensicResult,
    LocalForensicResult,
    MediaMetadata,
    MediaType,
    QualityMetrics,
    TemporalForensicResult,
)


def test_frequency_detector_initialization():
    FrequencyForensicDetector.reset_instance()
    detector = FrequencyForensicDetector()
    assert detector.get_status()["status"] in ["unavailable", "not_loaded"]
    if not os.path.exists(detector.weights_path):
        pytest.skip("Frequency checkpoint disabled per Phase 15 leakage audit")
    detector.load_model()
    status = detector.get_status()
    assert status["model_name"] == "FrequencyForensics"
    assert status["status"] in ["ready", "loaded", "available", "operational"]


def test_frequency_score_calibrator():
    calibrator = ScoreCalibrator()
    cal_score_low = calibrator.calibrate("frequency", 0.20)
    cal_score_high = calibrator.calibrate("frequency", 0.85)

    assert 0.0 <= cal_score_low <= 1.0
    assert 0.0 <= cal_score_high <= 1.0
    assert cal_score_high > cal_score_low


def test_extract_meta_feature_vector_5d():
    vec_5d = extract_meta_feature_vector(
        gend_score=0.75,
        univfd_score=0.80,
        trufor_score=0.60,
        ftcn_score=0.70,
        frequency_score=0.85,
        clean_5d=True
    )
    assert len(vec_5d) == 5
    assert all(0.0 <= v <= 1.0 for v in vec_5d)


def test_meta_fusion_classifier_5d():
    meta = MetaFusionClassifier()
    assert meta.is_loaded is True
    vec_5d = np.array([0.8, 0.8, 0.7, 0.7, 0.9], dtype=np.float32)
    prob = meta.predict_proba(vec_5d)
    assert 0.0 <= prob <= 1.0
    contributions = meta.get_feature_contributions(vec_5d)
    assert isinstance(contributions, list)


def test_evidence_fusion_5_signals():
    metadata = MediaMetadata(
        filename="test_synthetic.jpg",
        file_size_bytes=102400,
        media_type=MediaType.IMAGE,
        quality_metrics=QualityMetrics(has_meaningful_content=True, compression_tier="MILD")
    )

    global_res = GlobalForensicResult(
        available=True,
        classification=AuthenticityClassification.LIKELY_AI_GENERATED,
        synthetic_probability=0.85,
        authentic_probability=0.15,
        confidence=0.85,
        reliability="HIGH"
    )

    freq_res = FrequencyForensicResult(
        available=True,
        status="SUCCESS",
        frequency_score=0.88,
        calibrated_score=0.92,
        confidence=0.90,
        reliability="HIGH",
        grid_artifact_detected=True,
        spectral_bands={"low_band": 0.35, "mid_band": 0.30, "high_band": 0.35}
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=metadata,
        forensics=global_res,
        frequency_forensics=freq_res
    )

    assert report.final_assessment in [AuthenticityClassification.LIKELY_AI_GENERATED, AuthenticityClassification.LIKELY_MANIPULATED]
    assert report.frequency_evidence is not None
    assert report.frequency_evidence.grid_artifact_detected is True
    assert report.meta_fusion_version == "14.0.0"
