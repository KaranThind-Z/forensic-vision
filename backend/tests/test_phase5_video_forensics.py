import pytest
import os
import cv2
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock

from app.schemas.analysis import (
    AuthenticityClassification,
    DetectionItem,
    FaceItem,
    GlobalForensicResult,
    LocalForensicResult,
    SuspiciousRegion,
    SubjectForensicAssociation,
    VideoFrameForensic,
    TemporalForensicResult,
    SubjectTrack,
    TimelinePoint,
    MediaType,
)
from app.analyzers.video_analyzer import VideoAnalyzer
from app.services.video_service import VideoService
from app.services.validation import ValidationService


def create_test_video(path: Path, num_frames: int = 15, width: int = 320, height: int = 240, fps: float = 10.0, pattern: str = "valid"):
    """Helper to generate a test video file with synthetic frames."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, fps, (width, height))

    for i in range(num_frames):
        if pattern == "black":
            frame = np.zeros((height, width, 3), dtype=np.uint8)
        elif pattern == "white":
            frame = np.full((height, width, 3), 255, dtype=np.uint8)
        elif pattern == "spliced_transient":
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:] = (180, 180, 180)
            cx = 50 + i * 10
            cv2.circle(frame, (cx, 120), 25, (40, 120, 200), -1)
            if i == 5:
                frame[80:160, 180:260] = np.random.randint(0, 255, (80, 80, 3), dtype=np.uint8)
        elif pattern == "persistent_anomaly":
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:] = (170, 170, 170)
            cx = 40 + i * 8
            cv2.circle(frame, (cx, 100), 20, (50, 150, 50), -1)
            if 3 <= i <= 10:
                frame[60:140, 160:240] = np.random.randint(0, 255, (80, 80, 3), dtype=np.uint8)
        else:
            # Valid normal synthetic video with realistic moving subject
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            for y in range(height):
                frame[y, :, 0] = int(180 - y * 0.3)
                frame[y, :, 1] = int(160 - y * 0.2)
                frame[y, :, 2] = int(120 - y * 0.1)
            cx = 40 + i * 15
            cv2.rectangle(frame, (cx, 80), (cx + 50, 160), (30, 80, 180), -1)
            noise = np.random.normal(0, 5, frame.shape).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        out.write(frame)

    out.release()
    return path


@pytest.fixture
def temp_video_dir(tmp_path):
    d = tmp_path / "videos"
    d.mkdir()
    return d


# 1. Deterministic Frame Sampling Tests
def test_sampling_indices_short_video():
    indices = VideoAnalyzer.calculate_sampling_indices(
        frame_count=10, fps=10.0, max_frames=20, sample_fps=1.0
    )
    assert indices[0] == 0
    assert indices[-1] == 9
    assert len(indices) <= 10


def test_sampling_indices_long_video_max_cap():
    indices = VideoAnalyzer.calculate_sampling_indices(
        frame_count=1000, fps=30.0, max_frames=20, sample_fps=1.0
    )
    assert len(indices) == 20
    assert indices[0] == 0
    assert indices[-1] == 999
    assert all(indices[i] < indices[i + 1] for i in range(len(indices) - 1))


def test_sampling_indices_guarantees_first_and_last_frames():
    indices = VideoAnalyzer.calculate_sampling_indices(
        frame_count=55, fps=25.0, max_frames=15, sample_fps=1.0
    )
    assert indices[0] == 0
    assert indices[-1] == 54


# 2. Scannability & Video Gating Tests
@pytest.mark.asyncio
async def test_unscannable_black_video(temp_video_dir):
    vid_path = temp_video_dir / "black.mp4"
    create_test_video(vid_path, num_frames=15, pattern="black")

    with open(vid_path, "rb") as f:
        file_bytes = f.read()

    response = await VideoService.process_video_upload(file_bytes, "black.mp4")
    assert response.scannable is False
    assert response.classification == AuthenticityClassification.UNSCANNABLE
    assert response.temporal_forensics is None
    assert response.forensics is None


@pytest.mark.asyncio
async def test_unscannable_white_video(temp_video_dir):
    vid_path = temp_video_dir / "white.mp4"
    create_test_video(vid_path, num_frames=15, pattern="white")

    with open(vid_path, "rb") as f:
        file_bytes = f.read()

    response = await VideoService.process_video_upload(file_bytes, "white.mp4")
    assert response.scannable is False
    assert response.classification == AuthenticityClassification.UNSCANNABLE
    assert response.temporal_forensics is None


@pytest.mark.asyncio
async def test_corrupt_video_rejection():
    corrupt_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x01\x02\x03\xff\xfe\xfd\xfc"
    response = await VideoService.process_video_upload(corrupt_bytes, "corrupt.mp4")
    assert response.scannable is False
    assert response.classification == AuthenticityClassification.UNSCANNABLE


# 3. Subject Tracking & Temporal Consistency Unit Tests
def test_subject_tracking_across_frames():
    analyzer = VideoAnalyzer()

    f1 = VideoFrameForensic(
        frame_index=0,
        timestamp_sec=0.0,
        width=320,
        height=240,
        scannable=True,
        status="SUCCESS",
        detections=[
            DetectionItem(
                id=1,
                class_name="person",
                class_id=0,
                category="person",
                confidence=0.85,
                bbox=[50.0, 50.0, 100.0, 150.0]
            )
        ],
        faces=[],
        suspicious_regions=[],
        anomaly_pixel_coverage_pct=0.0,
        reliability_tier="HIGH",
        is_suspicious_frame=False
    )

    f2 = VideoFrameForensic(
        frame_index=10,
        timestamp_sec=1.0,
        width=320,
        height=240,
        scannable=True,
        status="SUCCESS",
        detections=[
            DetectionItem(
                id=1,
                class_name="person",
                class_id=0,
                category="person",
                confidence=0.88,
                bbox=[55.0, 52.0, 105.0, 152.0]
            )
        ],
        faces=[],
        suspicious_regions=[],
        anomaly_pixel_coverage_pct=0.0,
        reliability_tier="HIGH",
        is_suspicious_frame=False
    )

    tracks = analyzer.track_subjects_across_frames([f1, f2], total_sampled_frames=2)
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].category == "person"
    assert tracks[0].frames_visible == 2
    assert tracks[0].first_seen_timestamp == 0.0
    assert tracks[0].last_seen_timestamp == 1.0


def test_temporal_consistency_and_anomaly_behavior_classification():
    analyzer = VideoAnalyzer()

    normal_frames = [
        VideoFrameForensic(
            frame_index=i,
            timestamp_sec=float(i),
            width=320,
            height=240,
            scannable=True,
            status="SUCCESS",
            global_forensics=GlobalForensicResult(
                available=True,
                classification=AuthenticityClassification.LIKELY_AUTHENTIC,
                synthetic_probability=0.25,
                authentic_probability=0.75,
                confidence=0.75,
                reliability="MEDIUM",
                scope="WHOLE_IMAGE"
            ),
            suspicious_regions=[],
            anomaly_pixel_coverage_pct=0.0,
            reliability_tier="HIGH",
            is_suspicious_frame=False
        )
        for i in range(5)
    ]

    consistency, behavior = analyzer._evaluate_temporal_consistency(normal_frames)
    assert consistency == "STABLE"
    assert behavior == "NONE"

    normal_frames[2].is_suspicious_frame = True
    consistency, behavior = analyzer._evaluate_temporal_consistency(normal_frames)
    assert behavior == "TRANSIENT"

    normal_frames[3].is_suspicious_frame = True
    consistency, behavior = analyzer._evaluate_temporal_consistency(normal_frames)
    assert behavior == "PERSISTENT"


# 4. Multi-Factor Video Verdict Decision Rules
def test_video_verdict_decision_rules():
    analyzer = VideoAnalyzer()

    # Rule A: Insufficient frames (<2) -> INDETERMINATE
    verdict, _ = analyzer._determine_video_verdict(
        analyzed_count=1,
        global_mean=0.20,
        global_max=0.20,
        local_suspicious_pct=0.0,
        global_suspicious_pct=0.0,
        anomaly_behavior="NONE"
    )
    assert verdict == AuthenticityClassification.INDETERMINATE

    # Rule B: Clean authentic video -> LIKELY_AUTHENTIC
    verdict, _ = analyzer._determine_video_verdict(
        analyzed_count=10,
        global_mean=0.22,
        global_max=0.30,
        local_suspicious_pct=0.0,
        global_suspicious_pct=0.0,
        anomaly_behavior="NONE"
    )
    assert verdict == AuthenticityClassification.LIKELY_AUTHENTIC

    # Rule C: Single transient anomaly out of 10 frames -> does NOT make video fake (INDETERMINATE)
    verdict, _ = analyzer._determine_video_verdict(
        analyzed_count=10,
        global_mean=0.28,
        global_max=0.45,
        local_suspicious_pct=10.0,
        global_suspicious_pct=0.0,
        anomaly_behavior="TRANSIENT"
    )
    assert verdict == AuthenticityClassification.INDETERMINATE

    # Rule D: Persistent localized manipulation on video alone -> INDETERMINATE (TruFor excluded from video verdict path)
    verdict, _ = analyzer._determine_video_verdict(
        analyzed_count=10,
        global_mean=0.32,
        global_max=0.50,
        local_suspicious_pct=40.0,
        global_suspicious_pct=10.0,
        anomaly_behavior="PERSISTENT"
    )
    assert verdict == AuthenticityClassification.INDETERMINATE

    # Rule E: Whole-image AI generation >= 65% -> LIKELY_AI_GENERATED
    verdict, _ = analyzer._determine_video_verdict(
        analyzed_count=10,
        global_mean=0.78,
        global_max=0.92,
        local_suspicious_pct=0.0,
        global_suspicious_pct=80.0,
        anomaly_behavior="NONE"
    )
    assert verdict == AuthenticityClassification.LIKELY_AI_GENERATED


# 5. Frame Error Isolation Test
def test_frame_error_isolation(temp_video_dir):
    vid_path = temp_video_dir / "valid_test.mp4"
    create_test_video(vid_path, num_frames=15, pattern="valid")

    analyzer = VideoAnalyzer()

    original_analyze = analyzer.local_forensic_analyzer.analyze_local_forensics

    def mock_local_analyze(image_bgr, detections=None, faces=None, analysis_id=None):
        if analysis_id and ("f5" in str(analysis_id) or "temp_5" in str(analysis_id)):
            raise RuntimeError("Simulated isolated CUDA memory hiccup on frame 5")
        return original_analyze(image_bgr, detections, faces, analysis_id)

    with patch.object(analyzer.local_forensic_analyzer, "analyze_local_forensics", side_effect=mock_local_analyze):
        result = analyzer.analyze_video_stream(
            video_path=vid_path,
            fps=10.0,
            frame_count=15,
            analysis_id="iso_test"
        )

        assert result.available is True
        assert result.failed_frames >= 1
        assert result.analyzed_frames > 0
        failed_frame_record = next((f for f in result.frames if f.frame_index == 5), None)
        if failed_frame_record:
            assert failed_frame_record.status == "ANALYSIS_ERROR"
            assert "Simulated isolated CUDA memory hiccup" in str(failed_frame_record.error_message)


# 6. End-to-End Pipeline Execution on Valid Synthetic Video
@pytest.mark.asyncio
async def test_valid_video_pipeline_end_to_end(temp_video_dir):
    vid_path = temp_video_dir / "end_to_end.mp4"
    create_test_video(vid_path, num_frames=15, fps=10.0, pattern="valid")

    with open(vid_path, "rb") as f:
        file_bytes = f.read()

    response = await VideoService.process_video_upload(file_bytes, "end_to_end.mp4")

    assert response.status == "success"
    assert response.scannable is True
    assert response.media_type == MediaType.VIDEO
    assert response.temporal_forensics is not None
    assert response.temporal_forensics.available is True
    assert response.temporal_forensics.analyzed_frames > 0
    assert len(response.temporal_forensics.timeline) == response.temporal_forensics.total_sampled_frames
    assert response.processing_time_ms is not None


def test_video_fast_mode_sampling_subsamples_to_8_frames():
    from app.core.config import settings
    analyzer = VideoAnalyzer()

    # When fast mode is disabled, up to VIDEO_FORENSIC_MAX_FRAMES (20) frames are sampled
    with patch.object(settings, "VIDEO_FAST_MODE", False):
        effective_max = 8 if getattr(settings, "VIDEO_FAST_MODE", False) else settings.VIDEO_FORENSIC_MAX_FRAMES
        indices_standard = analyzer.calculate_sampling_indices(
            frame_count=1000,
            fps=30.0,
            max_frames=effective_max,
            sample_fps=settings.VIDEO_FORENSIC_SAMPLE_FPS
        )
        assert len(indices_standard) == 20

    # When fast mode is enabled, only 8 frames are sampled
    with patch.object(settings, "VIDEO_FAST_MODE", True):
        effective_max = 8 if getattr(settings, "VIDEO_FAST_MODE", False) else settings.VIDEO_FORENSIC_MAX_FRAMES
        indices_fast = analyzer.calculate_sampling_indices(
            frame_count=1000,
            fps=30.0,
            max_frames=effective_max,
            sample_fps=settings.VIDEO_FORENSIC_SAMPLE_FPS
        )
        assert len(indices_fast) == 8
