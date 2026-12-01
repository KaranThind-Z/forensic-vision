"""
Unit tests for Phase 39 Localization-Backed Verdict Override.
Validates that high object-level manipulation coverage (>70%) triggers an override
to LIKELY_MANIPULATED with HIGH confidence regardless of global model output.
"""

from pathlib import Path
import pytest

from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.schemas.analysis import (
    MediaType,
    MediaMetadata,
    AuthenticityClassification,
    ConfidenceLevel,
    GlobalForensicResult,
    ManipulatedObjectItem
)


def test_localization_backed_override_triggers_on_high_coverage():
    meta = MediaMetadata(filename="test_ai_image.jpg", media_type=MediaType.IMAGE, file_size_bytes=200000)
    
    # Simulate a case where Global detector says LIKELY_AUTHENTIC (85.6% authentic / 14.4% synth)
    # but Object Localization finds 81.7% manipulation coverage on Face #1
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
        manipulated_objects=[obj]
    )

    assert report.final_assessment == AuthenticityClassification.LIKELY_MANIPULATED
    assert report.confidence_level == ConfidenceLevel.HIGH
    assert report.localization_override_applied is True
    assert report.localization_override_details is not None
    assert "Face #1" in report.localization_override_details
    assert "81.7%" in report.localization_override_details


def test_localization_backed_override_ignores_low_coverage():
    meta = MediaMetadata(filename="authentic_webcam.jpg", media_type=MediaType.IMAGE, file_size_bytes=200000)
    
    # Authentic image with low coverage (< 30%)
    obj = ManipulatedObjectItem(
        id=None,
        label="Face #0",
        bbox=[100, 100, 300, 300],
        confidence=0.95,
        manipulation_coverage=0.12,
        status="AUTHENTIC / CLEAN",
        attributes={"coverage_percent": 12.0}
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
            synthetic_probability=0.05,
            authentic_probability=0.95,
            confidence=0.95,
            reliability="HIGH"
        ),
        manipulated_objects=[obj]
    )

    assert report.final_assessment == AuthenticityClassification.LIKELY_AUTHENTIC
    assert report.localization_override_applied is False
