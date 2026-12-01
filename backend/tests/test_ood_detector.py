"""
Unit tests for Phase 32 CLIP Mahalanobis Distance OOD Detector.
Validates distribution loading, Mahalanobis distance computation,
and out-of-distribution separation logic.
"""

from pathlib import Path
import numpy as np
import pytest

from app.models.ood_detector import CLIPOODDetector
from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.schemas.analysis import (
    MediaType, MediaMetadata, AuthenticityClassification,
    GlobalForensicResult
)


def test_clip_ood_detector_initialization():
    CLIPOODDetector.reset_instance()
    detector = CLIPOODDetector.get_instance()
    assert detector is not None
    assert detector.mean is not None
    assert detector.precision is not None
    assert detector.mean.shape == (768,)
    assert detector.precision.shape == (768, 768)
    assert detector.threshold > 0.0


def test_clip_ood_detector_mahalanobis_computation():
    CLIPOODDetector.reset_instance()
    detector = CLIPOODDetector.get_instance()
    
    # Distance to normalized mean direction (in-distribution baseline)
    mean_dir = detector.mean / np.linalg.norm(detector.mean)
    dist_mean = detector.compute_distance(mean_dir)
    assert dist_mean < detector.threshold

    # Distance to random far vector should be computed
    far_vec = np.random.randn(768).astype(np.float32)
    far_vec = far_vec / np.linalg.norm(far_vec)
    dist_far = detector.compute_distance(far_vec)
    assert dist_far > 0.0


def test_clip_ood_detector_separation():
    CLIPOODDetector.reset_instance()
    detector = CLIPOODDetector.get_instance()
    
    # In-distribution normalized mean evaluation -> is_ood = False, ood_status = 'normal'
    mean_dir = detector.mean / np.linalg.norm(detector.mean)
    res_auth = detector.evaluate_embedding(mean_dir)
    assert res_auth["is_ood"] is False
    assert res_auth["ood_status"] == "normal"
    assert res_auth["mahalanobis_distance"] < detector.threshold

    # Opposing vector with huge displacement -> is_ood = True, ood_status = 'unknown_synthesis'
    ortho_vec = -mean_dir
    res_ood = detector.evaluate_embedding(ortho_vec)
    assert res_ood["mahalanobis_distance"] > detector.threshold
    assert res_ood["is_ood"] is True
    assert res_ood["ood_status"] == "unknown_synthesis"
    assert "UNKNOWN_SYNTHESIS" in res_ood["explanation"]


def test_clip_ood_detector_empty_image_handling():
    CLIPOODDetector.reset_instance()
    detector = CLIPOODDetector.get_instance()
    res = detector.evaluate_image(None)
    assert res["is_ood"] is False
    assert res["ood_status"] == "normal"


def test_context_aware_ood_gate_behavior():
    CLIPOODDetector.reset_instance()
    meta = MediaMetadata(filename="test.jpg", media_type=MediaType.IMAGE, file_size_bytes=1000)
    
    # Test Case 1: Authentic image with high OOD distance but low fake signal
    report_auth = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        detections=[],
        faces=[],
        forensics=GlobalForensicResult(
            model_name="UnivFD",
            classification=AuthenticityClassification.LIKELY_AUTHENTIC,
            synthetic_probability=0.15,
            authentic_probability=0.85,
            confidence=0.85,
            reliability="HIGH"
        ),
        ood_metrics={
            "mahalanobis_distance": 58.0,
            "threshold": 48.0,
            "is_ood": True,
            "xception_score": 0.20
        }
    )
    assert report_auth.final_assessment == AuthenticityClassification.LIKELY_AUTHENTIC
    assert report_auth.ood_trigger is True
    assert report_auth.ood_override_applied is False
    assert report_auth.ood_status == "normal"

    # Test Case 2: Modern AI image with high OOD distance AND positive fake signal
    report_ai = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        detections=[],
        faces=[],
        ood_metrics={
            "mahalanobis_distance": 60.5,
            "threshold": 48.0,
            "is_ood": True,
            "xception_score": 0.55
        }
    )
    assert report_ai.final_assessment == AuthenticityClassification.UNKNOWN_SYNTHESIS
    assert report_ai.ood_trigger is True
    assert report_ai.ood_override_applied is True
    assert report_ai.ood_status == "unknown_synthesis"

    # Test Case 3: In-distribution deepfake (distance < threshold)
    report_fake = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        detections=[],
        faces=[],
        forensics=GlobalForensicResult(
            model_name="UnivFD",
            classification=AuthenticityClassification.LIKELY_AI_GENERATED,
            synthetic_probability=0.92,
            authentic_probability=0.08,
            confidence=0.92,
            reliability="HIGH"
        ),
        ood_metrics={
            "mahalanobis_distance": 35.0,
            "threshold": 48.0,
            "is_ood": False,
            "xception_score": 0.85
        }
    )
    assert report_fake.final_assessment == AuthenticityClassification.LIKELY_AI_GENERATED
    assert report_fake.ood_trigger is False
    assert report_fake.ood_override_applied is False
    assert report_fake.ood_status == "normal"


def test_confidence_gated_override_suppression():
    CLIPOODDetector.reset_instance()
    meta = MediaMetadata(filename="webcam.jpg", media_type=MediaType.IMAGE, file_size_bytes=1000)
    
    # Case 1: Webcam photo with D_M > threshold AND fake signal (Xception=0.55),
    # BUT base models confident authentic (UnivFD=77% authentic, TruFor peak=0.10)
    # -> Override MUST be suppressed, verdict LIKELY_AUTHENTIC
    report_suppressed = EvidenceFusionEngine.fuse(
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
        ood_metrics={
            "mahalanobis_distance": 58.5,
            "threshold": 48.0,
            "is_ood": True,
            "xception_score": 0.55
        }
    )
    assert report_suppressed.final_assessment == AuthenticityClassification.LIKELY_AUTHENTIC
    assert report_suppressed.ood_trigger is True
    assert report_suppressed.ood_override_applied is False
    assert report_suppressed.ood_status == "normal"
    assert "OOD override suppressed" in (report_suppressed.ood_override_reason or "")

    # Case 2: Modern AI image with D_M > threshold AND fake signal (Xception=0.55),
    # BUT base model is NOT confident (UnivFD=50% authentic <= 70%)
    # -> Override MUST apply, verdict UNKNOWN_SYNTHESIS
    report_overridden = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        detections=[],
        faces=[],
        forensics=GlobalForensicResult(
            model_name="UnivFD",
            classification=AuthenticityClassification.INDETERMINATE,
            synthetic_probability=0.50,
            authentic_probability=0.50,
            confidence=0.50,
            reliability="MEDIUM"
        ),
        ood_metrics={
            "mahalanobis_distance": 60.5,
            "threshold": 48.0,
            "is_ood": True,
            "xception_score": 0.55
        }
    )
    assert report_overridden.final_assessment == AuthenticityClassification.UNKNOWN_SYNTHESIS
    assert report_overridden.ood_trigger is True
    assert report_overridden.ood_override_applied is True
    assert report_overridden.ood_status == "unknown_synthesis"
    assert "OOD override applied" in (report_overridden.ood_override_reason or "")
