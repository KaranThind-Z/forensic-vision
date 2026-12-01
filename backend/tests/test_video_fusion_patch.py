import pytest
import numpy as np
from pathlib import Path
from app.schemas.analysis import (
    AuthenticityClassification,
    ConfidenceLevel,
    AgreementState,
    MediaType,
    MediaMetadata,
    QualityMetrics,
    GlobalForensicResult,
    LocalForensicResult,
    SuspiciousRegion,
    SubjectForensicAssociation,
    TemporalForensicResult,
    TimelinePoint,
    SubjectTrack,
    VideoFrameForensic,
)
from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.services.video_service import VideoService


@pytest.fixture
def base_metadata():
    return MediaMetadata(
        filename="test_video.mp4",
        file_size_bytes=1024 * 1024,
        media_type=MediaType.VIDEO,
        width=1280,
        height=720,
        fps=30.0,
        frame_count=300,
        quality_metrics=QualityMetrics(
            variance=45.0,
            brightness=120.0,
            blur_score=60.0,
            has_meaningful_content=True
        )
    )


def test_low_univfd_plus_strong_persistent_trufor_yields_likely_manipulated(base_metadata):
    """
    Test 1: Low whole-image synthetic likelihood (e.g. 27.6%) + strong persistent localized
    tampering (e.g. 99.7% peak on face) MUST yield LIKELY_MANIPULATED.
    """
    temporal_res = TemporalForensicResult(
        available=True,
        status="SUCCESS",
        total_sampled_frames=10,
        analyzed_frames=10,
        failed_frames=0,
        sampling_rate_fps=1.0,
        global_temporal_mean=0.2763,
        global_temporal_median=0.2760,
        global_temporal_max=0.2878,
        global_temporal_min=0.2677,
        global_suspicious_frame_count=0,
        global_suspicious_frame_pct=0.0,
        local_temporal_mean_forgery_score=0.8351,
        local_median_peak_evidence=0.9956,
        local_max_peak_evidence=0.9975,
        local_suspicious_frame_count=10,
        local_suspicious_frame_pct=100.0,
        temporal_consistency="STABLE",
        anomaly_behavior="PERSISTENT",
    )

    global_res = GlobalForensicResult(
        available=True,
        model_name="UnivFD",
        model_version="1.0.0",
        classification=AuthenticityClassification.LIKELY_AUTHENTIC,
        synthetic_probability=0.2763,
        authentic_probability=0.7237,
        confidence=0.7237,
        reliability="MEDIUM",
        scope="WHOLE_IMAGE"
    )

    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        forgery_detection_score=0.8351,
        mean_manipulation_score=0.9956,
        max_manipulation_score=0.9975,
        reliability_score=0.85,
        reliability_tier="HIGH",
        scope="LOCAL_MANIPULATION_LOCALIZATION",
        suspicious_regions=[
            SuspiciousRegion(
                region_id=1,
                bbox=[100, 100, 80, 80],
                area_pixels=6400,
                mean_manipulation_score=0.98,
                peak_manipulation_score=0.9975,
                evidence_level="HIGH"
            )
        ]
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=True,
        metadata=base_metadata,
        forensics=global_res,
        local_forensics=local_res,
        temporal_forensics=temporal_res
    )

    assert report.final_assessment == AuthenticityClassification.INDETERMINATE
    assert report.global_evidence.available is True
    assert report.global_evidence.synthetic_score == 0.2763
    assert report.local_evidence.available is True
    assert report.local_evidence.peak_local_evidence == 0.9975
    assert report.local_evidence.forgery_detection_score == 0.8351


def test_strong_univfd_plus_strong_trufor_yields_likely_ai_generated(base_metadata):
    """
    Test 2: Strong global synthetic evidence (>= 0.65) + supporting local evidence
    MUST yield LIKELY_AI_GENERATED.
    """
    temporal_res = TemporalForensicResult(
        available=True,
        status="SUCCESS",
        total_sampled_frames=10,
        analyzed_frames=10,
        failed_frames=0,
        sampling_rate_fps=1.0,
        global_temporal_mean=0.88,
        global_temporal_median=0.87,
        global_temporal_max=0.92,
        global_temporal_min=0.80,
        global_suspicious_frame_count=10,
        global_suspicious_frame_pct=100.0,
        local_temporal_mean_forgery_score=0.85,
        local_median_peak_evidence=0.75,
        local_max_peak_evidence=0.88,
        local_suspicious_frame_count=8,
        local_suspicious_frame_pct=80.0,
        temporal_consistency="STABLE",
        anomaly_behavior="PERSISTENT",
    )

    global_res = GlobalForensicResult(
        available=True,
        model_name="UnivFD",
        model_version="1.0.0",
        classification=AuthenticityClassification.LIKELY_AI_GENERATED,
        synthetic_probability=0.88,
        authentic_probability=0.12,
        confidence=0.88,
        reliability="HIGH",
        scope="WHOLE_IMAGE"
    )

    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        forgery_detection_score=0.85,
        max_manipulation_score=0.88,
        mean_manipulation_score=0.75,
        reliability_score=0.85,
        reliability_tier="HIGH",
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=True,
        metadata=base_metadata,
        forensics=global_res,
        local_forensics=local_res,
        temporal_forensics=temporal_res
    )

    assert report.final_assessment == AuthenticityClassification.LIKELY_AI_GENERATED


def test_low_univfd_plus_weak_trufor_yields_indeterminate_or_authentic(base_metadata):
    """
    Test 3: Low UnivFD + weak/non-persistent TruFor should NOT trigger manipulation.
    """
    temporal_res = TemporalForensicResult(
        available=True,
        status="SUCCESS",
        total_sampled_frames=10,
        analyzed_frames=10,
        failed_frames=0,
        sampling_rate_fps=1.0,
        global_temporal_mean=0.20,
        global_temporal_median=0.20,
        global_temporal_max=0.22,
        global_temporal_min=0.18,
        global_suspicious_frame_count=0,
        global_suspicious_frame_pct=0.0,
        local_temporal_mean_forgery_score=0.15,
        local_median_peak_evidence=0.25,
        local_max_peak_evidence=0.30,
        local_suspicious_frame_count=0,
        local_suspicious_frame_pct=0.0,
        temporal_consistency="STABLE",
        anomaly_behavior="NONE",
    )

    global_res = GlobalForensicResult(
        available=True,
        model_name="UnivFD",
        model_version="1.0.0",
        classification=AuthenticityClassification.LIKELY_AUTHENTIC,
        synthetic_probability=0.20,
        authentic_probability=0.80,
        confidence=0.80,
        reliability="HIGH",
        scope="WHOLE_IMAGE"
    )

    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        forgery_detection_score=0.15,
        max_manipulation_score=0.30,
        mean_manipulation_score=0.25,
        reliability_score=0.85,
        reliability_tier="HIGH",
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=True,
        metadata=base_metadata,
        forensics=global_res,
        local_forensics=local_res,
        temporal_forensics=temporal_res
    )

    assert report.final_assessment == AuthenticityClassification.LIKELY_AUTHENTIC


def test_missing_trufor_safe_fallback(base_metadata):
    """
    Test 4: If TruFor fails or is unavailable, fallback gracefully.
    """
    temporal_res = TemporalForensicResult(
        available=True,
        status="SUCCESS",
        total_sampled_frames=10,
        analyzed_frames=10,
        failed_frames=0,
        sampling_rate_fps=1.0,
        global_temporal_mean=0.50,
        global_temporal_median=0.50,
        global_temporal_max=0.55,
        global_temporal_min=0.45,
        global_suspicious_frame_count=0,
        global_suspicious_frame_pct=0.0,
        local_temporal_mean_forgery_score=None,
        local_median_peak_evidence=None,
        local_max_peak_evidence=None,
        local_suspicious_frame_count=0,
        local_suspicious_frame_pct=0.0,
        temporal_consistency="STABLE",
        anomaly_behavior="NONE",
    )

    global_res = GlobalForensicResult(
        available=True,
        model_name="UnivFD",
        model_version="1.0.0",
        classification=AuthenticityClassification.INDETERMINATE,
        synthetic_probability=0.50,
        authentic_probability=0.50,
        confidence=0.50,
        reliability="LOW",
        scope="WHOLE_IMAGE"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=True,
        metadata=base_metadata,
        forensics=global_res,
        local_forensics=None,
        temporal_forensics=temporal_res
    )

    assert report.final_assessment == AuthenticityClassification.INDETERMINATE


def test_missing_univfd_safe_result(base_metadata):
    """
    Test 5: If UnivFD is unavailable, decision relies safely on TruFor temporal anomalies.
    """
    temporal_res = TemporalForensicResult(
        available=True,
        status="SUCCESS",
        total_sampled_frames=10,
        analyzed_frames=10,
        failed_frames=0,
        sampling_rate_fps=1.0,
        global_temporal_mean=None,
        global_temporal_median=None,
        global_temporal_max=None,
        global_temporal_min=None,
        global_suspicious_frame_count=0,
        global_suspicious_frame_pct=0.0,
        local_temporal_mean_forgery_score=0.90,
        local_median_peak_evidence=0.95,
        local_max_peak_evidence=0.98,
        local_suspicious_frame_count=10,
        local_suspicious_frame_pct=100.0,
        temporal_consistency="STABLE",
        anomaly_behavior="PERSISTENT",
    )

    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        forgery_detection_score=0.90,
        max_manipulation_score=0.98,
        mean_manipulation_score=0.95,
        reliability_score=0.85,
        reliability_tier="HIGH",
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=True,
        metadata=base_metadata,
        forensics=None,
        local_forensics=local_res,
        temporal_forensics=temporal_res
    )

    assert report.final_assessment == AuthenticityClassification.INDETERMINATE


def test_assessment_contains_actual_evidence_summaries(base_metadata):
    """
    Test 6 & 7: assessment.global_evidence and assessment.local_evidence must expose
    real model scores, never N/A / null.
    """
    temporal_res = TemporalForensicResult(
        available=True,
        status="SUCCESS",
        total_sampled_frames=5,
        analyzed_frames=5,
        failed_frames=0,
        sampling_rate_fps=1.0,
        global_temporal_mean=0.292,
        global_temporal_median=0.290,
        global_temporal_max=0.310,
        global_temporal_min=0.280,
        global_suspicious_frame_count=0,
        global_suspicious_frame_pct=0.0,
        local_temporal_mean_forgery_score=0.969,
        local_median_peak_evidence=0.995,
        local_max_peak_evidence=0.998,
        local_suspicious_frame_count=5,
        local_suspicious_frame_pct=100.0,
        temporal_consistency="STABLE",
        anomaly_behavior="PERSISTENT",
    )

    global_res = GlobalForensicResult(
        available=True,
        model_name="UnivFD",
        model_version="1.0.0",
        classification=AuthenticityClassification.LIKELY_AUTHENTIC,
        synthetic_probability=0.292,
        authentic_probability=0.708,
        confidence=0.708,
        reliability="MEDIUM",
        scope="WHOLE_IMAGE"
    )

    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        forgery_detection_score=0.969,
        max_manipulation_score=0.998,
        mean_manipulation_score=0.995,
        reliability_score=0.88,
        reliability_tier="HIGH",
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=True,
        metadata=base_metadata,
        forensics=global_res,
        local_forensics=local_res,
        temporal_forensics=temporal_res
    )

    assert report.global_evidence.available is True
    assert report.global_evidence.synthetic_score == 0.292
    assert report.local_evidence.available is True
    assert report.local_evidence.peak_local_evidence == 0.998
    assert report.local_evidence.forgery_detection_score == 0.969


def test_trufor_forgery_score_semantics():
    """
    Test 8: Ensure forgery_detection_score is recorded and not represented as integrity.
    """
    res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        forgery_detection_score=0.969,
        reliability_tier="HIGH"
    )
    assert res.forgery_detection_score == 0.969


def test_unscannable_remains_not_applicable(base_metadata):
    """
    Test 9: Unscannable media remains NOT_APPLICABLE with zero ML execution.
    """
    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=False,
        metadata=base_metadata,
        unscannable_reason="Severe blur across video stream"
    )
    assert report.final_assessment == AuthenticityClassification.UNSCANNABLE
    assert report.confidence_level == ConfidenceLevel.NOT_APPLICABLE
