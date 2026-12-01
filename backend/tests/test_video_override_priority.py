import pytest
from app.schemas.analysis import (
    AuthenticityClassification,
    ConfidenceLevel,
    ManipulatedObjectItem,
    MediaType,
    MediaMetadata,
    QualityMetrics,
    TemporalForensicResult,
    SubjectTrack,
    VideoFrameForensic,
    LocalForensicResult,
    GlobalForensicResult,
)
from app.services.video_service import VideoService
from unittest.mock import patch, MagicMock


@pytest.mark.asyncio
async def test_video_localization_override_enforces_likely_manipulated():
    """
    Priority 0: If max_coverage > 0.70 for any tracked object in video,
    final video verdict MUST be LIKELY_MANIPULATED, confidence HIGH/MEDIUM,
    and final_score >= 0.75.
    """
    mock_meta = MediaMetadata(
        filename="deepfake_test.mp4",
        file_size_bytes=1000000,
        media_type=MediaType.VIDEO,
        fps=30.0,
        frame_count=30,
        quality_metrics=QualityMetrics(
            has_meaningful_content=True,
            compression_tier="MILD"
        )
    )

    # 1 tracked face with 85% coverage on at least one frame (max_coverage=0.85)
    # even if mean_coverage is diluted (0.25)
    obj = ManipulatedObjectItem(
        id=None,
        label="Face (Subject #1)",
        bbox=[100, 100, 200, 200],
        confidence=0.95,
        manipulation_coverage=0.85,
        status="LIKELY MANIPULATED",
        attributes={
            "category": "face",
            "max_coverage": 0.85,
            "mean_coverage": 0.25,
            "frames_with_high_coverage": 1
        }
    )

    track = SubjectTrack(
        track_id=1,
        category="person",
        class_name="person",
        first_seen_timestamp=0.0,
        last_seen_timestamp=1.0,
        frames_visible=5,
        total_sampled_frames=5,
        average_confidence=0.92,
        interpretation="Tracked person"
    )

    # Low global mean synthetic score (< 0.50) that would otherwise dilute to authentic
    temporal_result = TemporalForensicResult(
        available=True,
        status="SUCCESS",
        total_sampled_frames=5,
        analyzed_frames=5,
        failed_frames=0,
        sampling_rate_fps=1.0,
        global_temporal_mean=0.22,
        global_temporal_median=0.20,
        global_temporal_max=0.35,
        local_max_peak_evidence=0.85,
        manipulated_objects=[obj],
        subject_tracks=[track],
        frames=[]
    )

    with patch("app.services.validation.ValidationService.validate_file_extension"), \
         patch("app.services.validation.ValidationService.validate_file_size"), \
         patch("app.services.validation.ValidationService.validate_file_signature"), \
         patch("app.services.validation.ValidationService.generate_storage_path", return_value=MagicMock(exists=lambda: False)), \
         patch("builtins.open", MagicMock()), \
         patch("app.services.validation.ValidationService.inspect_video_quality", return_value=(True, "", mock_meta)), \
         patch("app.analyzers.video_analyzer.VideoAnalyzer.analyze_video_stream", return_value=temporal_result):

        resp = await VideoService.process_video_upload(b"fake_video_bytes", "deepfake_test.mp4")

        assert resp.classification == AuthenticityClassification.LIKELY_MANIPULATED
        assert resp.localization_override_applied is True
        assert resp.assessment is not None
        assert resp.assessment.final_assessment == AuthenticityClassification.LIKELY_MANIPULATED
        assert resp.assessment.localization_override_applied is True
        assert resp.assessment.confidence_level in [ConfidenceLevel.HIGH, ConfidenceLevel.MEDIUM]
        assert resp.forensics is not None
        assert resp.forensics.synthetic_probability >= 0.75


@pytest.mark.asyncio
async def test_video_authentic_not_overridden():
    """
    Ensure authentic video with low coverage (<=0.70) remains LIKELY_AUTHENTIC
    without localization override applied.
    """
    mock_meta = MediaMetadata(
        filename="real_test.mp4",
        file_size_bytes=1000000,
        media_type=MediaType.VIDEO,
        fps=30.0,
        frame_count=30,
        quality_metrics=QualityMetrics(
            has_meaningful_content=True,
            compression_tier="MILD"
        )
    )

    obj = ManipulatedObjectItem(
        id=None,
        label="Face (Subject #1)",
        bbox=[100, 100, 200, 200],
        confidence=0.95,
        manipulation_coverage=0.10,
        status="NO EVIDENCE OF MANIPULATION",
        attributes={
            "category": "face",
            "max_coverage": 0.10,
            "mean_coverage": 0.08,
            "frames_with_high_coverage": 0
        }
    )

    track = SubjectTrack(
        track_id=1,
        category="person",
        class_name="person",
        first_seen_timestamp=0.0,
        last_seen_timestamp=1.0,
        frames_visible=5,
        total_sampled_frames=5,
        average_confidence=0.92,
        interpretation="Tracked person"
    )

    temporal_result = TemporalForensicResult(
        available=True,
        status="SUCCESS",
        total_sampled_frames=5,
        analyzed_frames=5,
        failed_frames=0,
        sampling_rate_fps=1.0,
        global_temporal_mean=0.15,
        global_temporal_median=0.12,
        global_temporal_max=0.20,
        local_max_peak_evidence=0.15,
        manipulated_objects=[obj],
        subject_tracks=[track],
        frames=[]
    )

    with patch("app.services.validation.ValidationService.validate_file_extension"), \
         patch("app.services.validation.ValidationService.validate_file_size"), \
         patch("app.services.validation.ValidationService.validate_file_signature"), \
         patch("app.services.validation.ValidationService.generate_storage_path", return_value=MagicMock(exists=lambda: False)), \
         patch("builtins.open", MagicMock()), \
         patch("app.services.validation.ValidationService.inspect_video_quality", return_value=(True, "", mock_meta)), \
         patch("app.analyzers.video_analyzer.VideoAnalyzer.analyze_video_stream", return_value=temporal_result):

        resp = await VideoService.process_video_upload(b"real_video_bytes", "real_test.mp4")

        assert resp.classification == AuthenticityClassification.LIKELY_AUTHENTIC
        assert resp.localization_override_applied is False
        assert resp.assessment is not None
        assert resp.assessment.final_assessment == AuthenticityClassification.LIKELY_AUTHENTIC
        assert resp.assessment.localization_override_applied is False
        assert resp.forensics is not None
        assert resp.forensics.synthetic_probability < 0.50

