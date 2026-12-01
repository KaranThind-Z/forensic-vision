"""
Validation Test: Global Authentic Veto on News Anchor Video.
Simulates the authentic news anchor video (000.mp4) where:
- UniVFD / Global temporal mean = 0.2081 (< 0.25)
- TruFor peak local evidence = 0.9948 (> 0.80)
- Single-frame TruFor artifact created 100% face manipulation coverage.

Requires:
- Global Authentic Veto must trigger.
- The verdict must be LIKELY_AUTHENTIC (NOT overridden to LIKELY_MANIPULATED).
"""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.schemas.analysis import (
    AuthenticityClassification,
    GlobalForensicResult,
    LocalForensicResult,
    ManipulatedObjectItem,
    MediaMetadata,
    MediaType,
    QualityMetrics,
    SubjectTrack,
    TemporalForensicResult,
    VideoFrameForensic,
)


def test_news_anchor_veto():
    print("\n" + "="*70)
    print("RUNNING LOGIC TEST: News Anchor Video Global Authentic Veto")
    print("="*70)

    # 1. Authentic global score
    u_score = 0.2081
    g_score = 0.00
    peak_trufor = 0.9948

    global_res = GlobalForensicResult(
        available=True,
        model_name="EfficientNet-B2",
        model_version="VIDEO_TEMPORAL_AGGREGATE",
        classification=AuthenticityClassification.LIKELY_AUTHENTIC,
        synthetic_probability=u_score,
        authentic_probability=round(1.0 - u_score, 4),
        raw_score=-2.15,
        confidence=0.7919,
        reliability="HIGH",
        scope="WHOLE_IMAGE"
    )

    # 2. Local forensic result with peak spike
    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        forgery_detection_score=0.22,
        integrity_score=0.22,
        mean_manipulation_score=0.35,
        max_manipulation_score=peak_trufor,
        reliability_score=0.88,
        reliability_tier="HIGH",
        suspicious_regions=[]
    )

    # 3. High coverage object (isolated single-frame compression patch overlapping face)
    face_obj = ManipulatedObjectItem(
        label="Face (Subject #1)",
        bbox=[100, 100, 200, 200],
        manipulation_coverage=1.00,  # 100% coverage
        status="LIKELY MANIPULATED",
        attributes={"max_coverage": 1.00}
    )

    metadata = MediaMetadata(
        filename="000.mp4",
        file_size_bytes=4500000,
        media_type=MediaType.VIDEO,
        fps=30.0,
        frame_count=300,
        duration_seconds=10.0,
        quality_metrics=QualityMetrics(
            has_meaningful_content=True,
            compression_tier="MILD",
            blur_score=350.0
        )
    )

    # Execute EvidenceFusionEngine.fuse directly
    fusion_report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=True,
        metadata=metadata,
        forensics=global_res,
        local_forensics=local_res,
        manipulated_objects=[face_obj],
        ood_metrics={"is_ood": False, "mahalanobis_distance": 22.5, "threshold": 48.0},
        gend_score=g_score
    )

    print(f"Direct EvidenceFusionEngine output:")
    print(f"  - Final Assessment             : {fusion_report.final_assessment}")
    print(f"  - Confidence Level             : {fusion_report.confidence_level}")
    print(f"  - Localization Override Applied : {fusion_report.localization_override_applied}")
    print(f"  - Global Authentic Veto Applied: {fusion_report.global_authentic_veto_applied}")
    print(f"  - Veto Details                 : {fusion_report.global_authentic_veto_details}")

    assert fusion_report.global_authentic_veto_applied is True, "FAIL: Global Authentic Veto was not applied!"
    assert fusion_report.localization_override_applied is False, "FAIL: Localization override was not suppressed!"
    assert fusion_report.final_assessment == AuthenticityClassification.LIKELY_AUTHENTIC, (
        f"FAIL: Expected LIKELY_AUTHENTIC, got {fusion_report.final_assessment}"
    )

    # Now simulate VideoService aggregation logic
    temporal_result = TemporalForensicResult(
        available=True,
        status="SUCCESS",
        total_sampled_frames=10,
        analyzed_frames=10,
        failed_frames=0,
        sampling_rate_fps=1.0,
        global_temporal_mean=u_score,
        local_max_peak_evidence=peak_trufor,
        subject_tracks=[
            SubjectTrack(
                track_id=1,
                category="person",
                class_name="Face (Subject #1)",
                first_seen_timestamp=0.0,
                last_seen_timestamp=10.0,
                frames_visible=10,
                total_sampled_frames=10,
                average_confidence=0.98,
                face_detected_count=10,
                anomaly_overlap_frames=1,
                anomaly_overlap_pct=10.0,
                interpretation="Tracked face with single-frame anomaly overlap"
            )
        ],
        frames=[]
    )

    # Test VideoService veto propagation
    synth_score = float(global_res.synthetic_probability or 0.0)
    peak_score = float(temporal_result.local_max_peak_evidence or 0.0)

    global_veto_active = (
        bool(getattr(fusion_report, "global_authentic_veto_applied", False))
        or ((peak_score > 0.80 or has_high_coverage_obj) and g_score < settings.FUSION_SIMPLE_THRESHOLD and synth_score < 0.50)
    )

    has_high_coverage_obj = True
    override_triggered = (
        (bool(getattr(fusion_report, "localization_override_applied", False))
        or has_high_coverage_obj)
        and not global_veto_active
    )

    if override_triggered:
        final_video_verdict = AuthenticityClassification.LIKELY_MANIPULATED
    else:
        final_video_verdict = fusion_report.final_assessment

    print(f"\nVideoService Aggregated Verdict:")
    print(f"  - global_veto_active           : {global_veto_active}")
    print(f"  - override_triggered           : {override_triggered}")
    print(f"  - final_video_verdict          : {final_video_verdict}")

    assert global_veto_active is True, "FAIL: VideoService global_veto_active is False!"
    assert override_triggered is False, "FAIL: VideoService override_triggered was not blocked by veto!"
    assert final_video_verdict == AuthenticityClassification.LIKELY_AUTHENTIC, (
        f"FAIL: Expected final video verdict LIKELY_AUTHENTIC, got {final_video_verdict}"
    )

    print("\n>>> ALL ASSERTIONS PASSED: News anchor video triggers LIKELY_AUTHENTIC! <<<\n")


if __name__ == "__main__":
    test_news_anchor_veto()
