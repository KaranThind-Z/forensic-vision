"""
Unit tests for Phase 40 Override Priority & OOD Trigger Boolean Logic.
Validates that Localization-Backed Verdict Override is the FINAL authority
on the verdict, taking absolute precedence over INDETERMINATE, UNKNOWN_SYNTHESIS,
and all conflicting detector cues.
"""

import pytest
from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.schemas.analysis import (
    MediaType,
    MediaMetadata,
    AuthenticityClassification,
    ConfidenceLevel,
    GlobalForensicResult,
    LocalForensicResult,
    ManipulatedObjectItem
)


def test_localization_override_overrules_meta_indeterminate():
    meta = MediaMetadata(filename="test_ai_image.jpg", media_type=MediaType.IMAGE, file_size_bytes=200000)
    
    # UnivFD fooled (authentic), TruFor found local anomaly (conflict -> raw verdict would be INDETERMINATE)
    obj = ManipulatedObjectItem(
        id=None,
        label="Face #1",
        bbox=[100, 100, 300, 300],
        confidence=0.98,
        manipulation_coverage=0.817,
        status="LIKELY MANIPULATED",
        attributes={"coverage_percent": 81.7}
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        detections=[],
        faces=[],
        forensics=GlobalForensicResult(
            model_name="UnivFD",
            classification=AuthenticityClassification.LIKELY_AUTHENTIC,
            synthetic_probability=0.144,
            authentic_probability=0.856,
            confidence=0.856,
            reliability="HIGH"
        ),
        local_forensics=LocalForensicResult(
            model_name="TruFor",
            status="SUCCESS",
            forgery_detection_score=0.51,
            max_manipulation_score=0.999,
            reliability_tier="HIGH"
        ),
        ood_metrics={
            "mahalanobis_distance": 52.04,
            "threshold": 48.0,
            "is_ood": True,
            "xception_score": 0.55
        },
        manipulated_objects=[obj]
    )

    # Must be LIKELY_MANIPULATED with HIGH confidence
    assert report.final_assessment == AuthenticityClassification.LIKELY_MANIPULATED
    assert report.confidence_level == ConfidenceLevel.HIGH
    assert report.localization_override_applied is True
    assert report.localization_override_details == "Manipulation localized on Face #1 with 81.7% coverage."
    assert report.ood_trigger is True


def test_ood_trigger_boolean_true_when_above_threshold():
    meta = MediaMetadata(filename="test_ood.jpg", media_type=MediaType.IMAGE, file_size_bytes=1000)
    
    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        detections=[],
        faces=[],
        ood_metrics={
            "mahalanobis_distance": 52.04,
            "threshold": 48.0,
            "is_ood": True,
            "xception_score": 0.55
        }
    )

    assert report.ood_trigger is True
    assert report.ood_distance == 52.04
    assert report.ood_threshold == 48.0
