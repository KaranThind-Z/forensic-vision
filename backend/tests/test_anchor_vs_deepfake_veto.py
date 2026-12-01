"""
Verification test comparing:
1. Real News Anchor Video: Global Authentic Veto MUST fire, yielding LIKELY_AUTHENTIC.
2. Deepfake Video: Global Authentic Veto MUST NOT fire, yielding LIKELY_MANIPULATED.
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
)


def test_news_anchor_veto_fires():
    """News anchor video: authentic global score (0.2081) under broadcast compression vetoes TruFor spike."""
    metadata = MediaMetadata(
        filename="000.mp4",
        file_size_bytes=4500000,
        media_type=MediaType.VIDEO,
        fps=30.0,
        frame_count=300,
        duration_seconds=10.0,
        quality_metrics=QualityMetrics(has_meaningful_content=True, compression_tier="MILD", blur_score=350.0),
    )

    global_res = GlobalForensicResult(
        available=True,
        model_name="EfficientNet-B2",
        model_version="VIDEO_TEMPORAL_AGGREGATE",
        classification=AuthenticityClassification.LIKELY_AUTHENTIC,
        synthetic_probability=0.2081,
        authentic_probability=0.7919,
        raw_score=-2.15,
        confidence=0.7919,
        reliability="HIGH",
        scope="WHOLE_IMAGE",
    )

    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        forgery_detection_score=0.22,
        integrity_score=0.22,
        mean_manipulation_score=0.35,
        max_manipulation_score=0.9948,
        reliability_score=0.88,
        reliability_tier="HIGH",
        suspicious_regions=[],
    )

    face_obj = ManipulatedObjectItem(
        label="Face (Subject #1)",
        bbox=[100, 100, 200, 200],
        manipulation_coverage=1.00,
        status="LIKELY MANIPULATED",
        attributes={"max_coverage": 1.00},
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=True,
        metadata=metadata,
        forensics=global_res,
        local_forensics=local_res,
        manipulated_objects=[face_obj],
        ood_metrics={"is_ood": False, "mahalanobis_distance": 22.5, "threshold": 48.0},
        gend_score=0.00,
    )

    assert report.global_authentic_veto_applied is True, "FAIL: Veto was not applied for news anchor"
    assert report.localization_override_applied is False, "FAIL: Localization override was not suppressed"
    assert report.final_assessment == AuthenticityClassification.LIKELY_AUTHENTIC, (
        f"FAIL: Expected LIKELY_AUTHENTIC, got {report.final_assessment}"
    )
    print("[PASS] News Anchor Video: Global Authentic Veto fired and yielded LIKELY_AUTHENTIC")


def test_deepfake_video_veto_does_not_fire():
    """Deepfake video: high global synthetic score (0.85) and high coverage -> Veto must NOT fire."""
    metadata = MediaMetadata(
        filename="deepfake_manipulated.mp4",
        file_size_bytes=5200000,
        media_type=MediaType.VIDEO,
        fps=30.0,
        frame_count=300,
        duration_seconds=10.0,
        quality_metrics=QualityMetrics(has_meaningful_content=True, compression_tier="MILD", blur_score=310.0),
    )

    global_res = GlobalForensicResult(
        available=True,
        model_name="EfficientNet-B2",
        model_version="VIDEO_TEMPORAL_AGGREGATE",
        classification=AuthenticityClassification.LIKELY_MANIPULATED,
        synthetic_probability=0.8500,
        authentic_probability=0.1500,
        raw_score=2.85,
        confidence=0.8500,
        reliability="HIGH",
        scope="WHOLE_IMAGE",
    )

    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        forgery_detection_score=0.88,
        integrity_score=0.12,
        mean_manipulation_score=0.82,
        max_manipulation_score=0.9850,
        reliability_score=0.92,
        reliability_tier="HIGH",
        suspicious_regions=[],
    )

    face_obj = ManipulatedObjectItem(
        label="Face (Subject #1)",
        bbox=[120, 110, 240, 230],
        manipulation_coverage=0.85,
        status="LIKELY MANIPULATED",
        attributes={"max_coverage": 0.85},
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=True,
        metadata=metadata,
        forensics=global_res,
        local_forensics=local_res,
        manipulated_objects=[face_obj],
        ood_metrics={"is_ood": False, "mahalanobis_distance": 25.0, "threshold": 48.0},
        gend_score=0.80,
    )

    assert report.global_authentic_veto_applied is False, "FAIL: Veto fired on genuine deepfake!"
    assert report.final_assessment == AuthenticityClassification.LIKELY_MANIPULATED, (
        f"FAIL: Expected LIKELY_MANIPULATED, got {report.final_assessment}"
    )
    print("[PASS] Deepfake Video: Global Authentic Veto did NOT fire and yielded LIKELY_MANIPULATED")


if __name__ == "__main__":
    test_news_anchor_veto_fires()
    test_deepfake_video_veto_does_not_fire()
    print("\n>>> ALL VERIFICATION CHECKS PASSED: Priority 3 Complete! <<<\n")
