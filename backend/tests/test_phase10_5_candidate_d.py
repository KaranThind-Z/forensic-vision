"""
Unit tests for Phase 10.5 Candidate D Experimental Fusion Engine & Runner.
Ensures experimental isolation, mathematical correctness, and non-regression.
"""

import pytest
from evaluation.experimental.candidate_d_config import CandidateDConfig
from evaluation.experimental.candidate_d_fusion import CandidateDFusionEngine
from evaluation.experimental.candidate_d_runner import parse_bool, parse_float


def test_candidate_d_config_integrity():
    cfg = CandidateDConfig()
    d = cfg.to_dict()
    assert d["GLOBAL_SYNTHETIC_HIGH"] == 0.65
    assert d["GLOBAL_AUTHENTIC_LOW"] == 0.35
    assert d["LOCAL_PEAK_HIGH_EVIDENCE"] == 0.70
    assert d["FORGERY_SCORE_MODERATE"] == 0.60
    assert d["SPATIAL_OVERLAP_STRONG"] == 0.30


def test_candidate_d_whole_frame_ai_generation():
    verdict, conf, reason = CandidateDFusionEngine.evaluate_sample(
        univfd_synthetic_probability=0.85,
        trufor_peak_local_evidence=0.40,
        trufor_forgery_score=0.30,
        subject_max_anomaly_overlap_pct=0.0,
        video_persistent_anomaly=True,
    )
    assert verdict == "LIKELY_AI_GENERATED"
    assert conf == "HIGH"
    assert "Candidate D" in reason


def test_candidate_d_corroborated_manipulation():
    verdict, conf, reason = CandidateDFusionEngine.evaluate_sample(
        univfd_synthetic_probability=0.25,
        trufor_peak_local_evidence=0.95,
        trufor_forgery_score=0.80,
        subject_max_anomaly_overlap_pct=45.0,
        video_persistent_anomaly=True,
    )
    assert verdict == "LIKELY_MANIPULATED"
    assert conf == "HIGH"


def test_candidate_d_conflicting_peak_vs_low_forgery_score():
    # Elevated peak but low forgery score and authentic global baseline -> INDETERMINATE
    verdict, conf, reason = CandidateDFusionEngine.evaluate_sample(
        univfd_synthetic_probability=0.26,
        trufor_peak_local_evidence=0.99,
        trufor_forgery_score=0.35,  # low forgery score
        subject_max_anomaly_overlap_pct=20.0,
        video_persistent_anomaly=True,
    )
    assert verdict == "INDETERMINATE"
    assert conf == "LOW"
    assert "Conflicting evidence" in reason


def test_candidate_d_authentic_baseline():
    verdict, conf, reason = CandidateDFusionEngine.evaluate_sample(
        univfd_synthetic_probability=0.20,
        trufor_peak_local_evidence=0.30,
        trufor_forgery_score=0.25,
        subject_max_anomaly_overlap_pct=0.0,
        video_persistent_anomaly=False,
    )
    assert verdict == "LIKELY_AUTHENTIC"


def test_parse_helpers():
    assert parse_float("0.85") == 0.85
    assert parse_float(None) is None
    assert parse_float("invalid") is None
    assert parse_bool("True") is True
    assert parse_bool("false") is False
    assert parse_bool(None) is False
