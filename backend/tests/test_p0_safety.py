import pytest
from pathlib import Path
from unittest.mock import patch
import torch

from app.core.config import settings
from app.models.global_forensics import GlobalForensicDetector
from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.schemas.analysis import (
    AuthenticityClassification,
    GlobalForensicResult,
    LocalForensicResult,
    TemporalForensicResult,
    MediaType,
    MediaMetadata
)


def test_fusion_weights_config():
    """Verifies that P0 configuration parameters exist with correct types and keys."""
    assert hasattr(settings, "FUSION_WEIGHTS_IMAGE")
    assert hasattr(settings, "FUSION_WEIGHTS_VIDEO")
    assert hasattr(settings, "NPR_ENABLED_FOR_VIDEO")
    assert settings.NPR_ENABLED_FOR_VIDEO is False
    assert "univfd" in settings.FUSION_WEIGHTS_VIDEO
    assert "gend" in settings.FUSION_WEIGHTS_VIDEO
    assert "trufor" in settings.FUSION_WEIGHTS_IMAGE


def test_univfd_missing_checkpoint_raises(tmp_path):
    """Verifies that a missing UnivFD checkpoint raises FileNotFoundError and fails initialization safely."""
    non_existent = tmp_path / "missing_univfd.pth"
    detector = GlobalForensicDetector(weights_path=str(non_existent))
    detector._initialized = False
    detector._is_loaded = False
    detector.weights_path = non_existent

    # Attempting to load with missing path should fail and record load error
    res = detector.load_model()
    assert res is False
    assert detector._is_loaded is False
    assert detector._load_error is not None
    assert "FileNotFoundError" in detector._load_error or "missing" in detector._load_error.lower()
    assert detector.get_status()["univfd_probe_ok"] is False


def test_video_fusion_excludes_trufor():
    """Verifies that video fusion does not produce false alarms from localized TruFor anomalies on authentic video."""
    meta = MediaMetadata(filename="test_video.mp4", file_size_bytes=1048576, media_type=MediaType.VIDEO, width=1920, height=1080)
    
    # Authentic global signal (0.10) with elevated localized anomaly (0.80)
    global_ev = GlobalForensicResult(
        available=True,
        model_name="UnivFD",
        classification=AuthenticityClassification.LIKELY_AUTHENTIC,
        synthetic_probability=0.10,
        authentic_probability=0.90,
        confidence=0.90,
        reliability="HIGH",
        scope="WHOLE_IMAGE"
    )
    local_ev = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        mean_manipulation_score=0.75,
        max_manipulation_score=0.85,
        reliability_score=0.90,
        reliability_tier="HIGH",
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )
    temporal_ev = TemporalForensicResult(
        available=True,
        total_sampled_frames=10,
        analyzed_frames=10,
        sampling_rate_fps=1.0,
        valid_frame_ratio=1.0,
        global_temporal_mean=0.10,
        global_temporal_median=0.10,
        local_max_peak_evidence=0.85,
        local_median_peak_evidence=0.75,
        local_suspicious_frame_count=8,
        local_suspicious_frame_pct=80.0,
        anomaly_behavior="PERSISTENT",
        temporal_consistency="STABLE"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=True,
        metadata=meta,
        forensics=global_ev,
        local_forensics=local_ev,
        temporal_forensics=temporal_ev
    )

    # Must NOT classify as LIKELY_MANIPULATED solely due to TruFor
    assert report.final_assessment != AuthenticityClassification.LIKELY_MANIPULATED
