import pytest
import numpy as np
import cv2
from pathlib import Path

from app.core.config import settings
from app.schemas.analysis import (
    AgreementState,
    AnalysisResponse,
    AuthenticityClassification,
    ConfidenceLevel,
    DecisionFactor,
    DetectionItem,
    EvidenceStrength,
    FaceItem,
    FinalAssessmentReport,
    GlobalForensicResult,
    LocalAnomalyStrength,
    LocalForensicResult,
    MediaMetadata,
    MediaType,
    QualityEvidenceSummary,
    QualityMetrics,
    QualityStatus,
    SubjectForensicAssociation,
    SubjectTrack,
    SuspiciousRegion,
    TemporalEvidenceSummary,
    TemporalForensicResult,
    TimelinePoint,
    VideoFrameForensic,
)
from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.services.image_service import ImageService
from app.services.video_service import VideoService


def create_dummy_metadata(width=1920, height=1080, media_type=MediaType.IMAGE, blur=45.0, brightness=120.0, variance=65.0, scannable=True):
    return MediaMetadata(
        filename="test_media.jpg" if media_type == MediaType.IMAGE else "test_media.mp4",
        file_size_bytes=102400,
        media_type=media_type,
        width=width,
        height=height,
        quality_metrics=QualityMetrics(
            blur_score=blur,
            brightness=brightness,
            variance=variance,
            has_meaningful_content=scannable,
            unscannable_reason=None if scannable else "Failed test check"
        )
    )


# =========================================================================
# TEST CASES A - G: IMAGE EVIDENCE FUSION MATRIX
# =========================================================================

def test_case_a_strong_global_strong_local():
    """
    Case A: Global synthetic STRONG (>=0.65) + Local manipulation STRONG (>=0.65)
    Expected: LIKELY_AI_GENERATED or LIKELY_MANIPULATED, STRONG_AGREEMENT, HIGH confidence
    """
    meta = create_dummy_metadata()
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
        integrity_score=0.85,
        mean_manipulation_score=0.55,
        max_manipulation_score=0.92,
        reliability_score=0.80,
        reliability_tier="HIGH",
        suspicious_regions=[
            SuspiciousRegion(
                region_id=1,
                bbox=[100, 100, 50, 50],
                area_pixels=2500,
                mean_manipulation_score=0.75,
                peak_manipulation_score=0.92,
                evidence_level="HIGH"
            )
        ],
        subject_associations=[],
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=global_res,
        local_forensics=local_res
    )

    assert report.final_assessment in [AuthenticityClassification.LIKELY_AI_GENERATED, AuthenticityClassification.LIKELY_MANIPULATED]
    assert report.agreement_state == AgreementState.STRONG_AGREEMENT
    assert report.confidence_level == ConfidenceLevel.HIGH
    assert len(report.decision_factors) >= 2
    assert any(df.source == "UnivFD Global" and df.influence == "positive" for df in report.decision_factors)
    assert any(df.source == "TruFor Local" and df.influence == "positive" for df in report.decision_factors)


def test_case_b_strong_global_weak_or_no_local():
    """
    Case B: Global synthetic STRONG (>=0.65) + Local manipulation WEAK/NONE
    Expected: LIKELY_AI_GENERATED, PARTIAL_AGREEMENT
    """
    meta = create_dummy_metadata()
    global_res = GlobalForensicResult(
        available=True,
        model_name="UnivFD",
        model_version="1.0.0",
        classification=AuthenticityClassification.LIKELY_AI_GENERATED,
        synthetic_probability=0.90,
        authentic_probability=0.10,
        confidence=0.90,
        reliability="HIGH",
        scope="WHOLE_IMAGE"
    )
    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        integrity_score=0.15,
        mean_manipulation_score=0.08,
        max_manipulation_score=0.22,
        reliability_score=0.75,
        reliability_tier="MEDIUM",
        suspicious_regions=[],
        subject_associations=[],
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=global_res,
        local_forensics=local_res
    )

    assert report.final_assessment == AuthenticityClassification.LIKELY_AI_GENERATED
    assert report.global_evidence.strength == EvidenceStrength.STRONG
    assert report.local_evidence.strength == LocalAnomalyStrength.NO_LOCAL_ANOMALY


def test_case_c_authentic_global_strong_local_conflict():
    """
    Case C (CRITICAL REQUIREMENT):
    Global authentic (<=0.35) + Local STRONG manipulation (>=0.65)
    Expected: INDETERMINATE, CONFLICTING, LOW confidence
    Must explain: "Localized forensic anomalies were detected, but global synthetic evidence is not sufficiently supportive..."
    """
    meta = create_dummy_metadata()
    global_res = GlobalForensicResult(
        available=True,
        model_name="UnivFD",
        model_version="1.0.0",
        classification=AuthenticityClassification.LIKELY_AUTHENTIC,
        synthetic_probability=0.15,
        authentic_probability=0.85,
        confidence=0.85,
        reliability="HIGH",
        scope="WHOLE_IMAGE"
    )
    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        integrity_score=0.88,
        mean_manipulation_score=0.60,
        max_manipulation_score=0.94,
        reliability_score=0.85,
        reliability_tier="HIGH",
        suspicious_regions=[
            SuspiciousRegion(
                region_id=1,
                bbox=[50, 50, 80, 80],
                area_pixels=6400,
                mean_manipulation_score=0.80,
                peak_manipulation_score=0.94,
                evidence_level="HIGH"
            )
        ],
        subject_associations=[],
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=global_res,
        local_forensics=local_res
    )

    assert report.final_assessment == AuthenticityClassification.INDETERMINATE
    assert report.agreement_state == AgreementState.CONFLICTING
    assert report.confidence_level == ConfidenceLevel.LOW
    # Verify required cautious explanation phrasing
    explanation_text = " ".join(report.explanation)
    assert "Localized forensic anomalies were detected" in explanation_text or "disagree" in explanation_text


def test_case_d_authentic_global_moderate_local():
    """
    Case D: Global authentic + Local moderate anomaly
    Expected: INDETERMINATE
    """
    meta = create_dummy_metadata()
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
        integrity_score=0.45,
        mean_manipulation_score=0.30,
        max_manipulation_score=0.58,
        reliability_score=0.65,
        reliability_tier="MEDIUM",
        suspicious_regions=[
            SuspiciousRegion(
                region_id=1,
                bbox=[20, 20, 30, 30],
                area_pixels=900,
                mean_manipulation_score=0.45,
                peak_manipulation_score=0.58,
                evidence_level="MODERATE"
            )
        ],
        subject_associations=[],
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=global_res,
        local_forensics=local_res
    )

    assert report.final_assessment == AuthenticityClassification.INDETERMINATE


def test_case_e_authentic_global_weak_local():
    """
    Case E: Global authentic + Local weak anomaly
    Expected: LIKELY_AUTHENTIC with a cautionary note
    """
    meta = create_dummy_metadata()
    global_res = GlobalForensicResult(
        available=True,
        model_name="UnivFD",
        model_version="1.0.0",
        classification=AuthenticityClassification.LIKELY_AUTHENTIC,
        synthetic_probability=0.18,
        authentic_probability=0.82,
        confidence=0.82,
        reliability="HIGH",
        scope="WHOLE_IMAGE"
    )
    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        integrity_score=0.25,
        mean_manipulation_score=0.12,
        max_manipulation_score=0.42,
        reliability_score=0.60,
        reliability_tier="MEDIUM",
        suspicious_regions=[
            SuspiciousRegion(
                region_id=1,
                bbox=[10, 10, 15, 15],
                area_pixels=225,
                mean_manipulation_score=0.35,
                peak_manipulation_score=0.42,
                evidence_level="LOW"
            )
        ],
        subject_associations=[],
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=global_res,
        local_forensics=local_res
    )

    assert report.final_assessment == AuthenticityClassification.LIKELY_AUTHENTIC


def test_case_f_indeterminate_global_and_local():
    """
    Case F: Global indeterminate (0.45) + Local indeterminate
    Expected: INDETERMINATE
    """
    meta = create_dummy_metadata()
    global_res = GlobalForensicResult(
        available=True,
        model_name="UnivFD",
        model_version="1.0.0",
        classification=AuthenticityClassification.INDETERMINATE,
        synthetic_probability=0.48,
        authentic_probability=0.52,
        confidence=0.52,
        reliability="LOW",
        scope="WHOLE_IMAGE"
    )
    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        integrity_score=0.35,
        mean_manipulation_score=0.20,
        max_manipulation_score=0.42,
        reliability_score=0.50,
        reliability_tier="LOW",
        suspicious_regions=[],
        subject_associations=[],
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=global_res,
        local_forensics=local_res
    )

    assert report.final_assessment == AuthenticityClassification.INDETERMINATE


def test_case_g_authentic_global_no_local_anomaly():
    """
    Case G: Global authentic (0.10) + Local NO anomaly
    Expected: LIKELY_AUTHENTIC, STRONG_AGREEMENT, HIGH confidence
    """
    meta = create_dummy_metadata()
    global_res = GlobalForensicResult(
        available=True,
        model_name="UnivFD",
        model_version="1.0.0",
        classification=AuthenticityClassification.LIKELY_AUTHENTIC,
        synthetic_probability=0.10,
        authentic_probability=0.90,
        confidence=0.90,
        reliability="HIGH",
        scope="WHOLE_IMAGE"
    )
    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        integrity_score=0.05,
        mean_manipulation_score=0.03,
        max_manipulation_score=0.15,
        reliability_score=0.85,
        reliability_tier="HIGH",
        suspicious_regions=[],
        subject_associations=[],
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=global_res,
        local_forensics=local_res
    )

    assert report.final_assessment == AuthenticityClassification.LIKELY_AUTHENTIC
    assert report.agreement_state == AgreementState.STRONG_AGREEMENT
    assert report.confidence_level == ConfidenceLevel.HIGH


# =========================================================================
# UNSCANNABLE & INSUFFICIENT MEDIA HANDLING
# =========================================================================

def test_unscannable_media_skips_evidence_fusion():
    """
    If media is UNSCANNABLE from Phase 1, verdict must be strictly UNSCANNABLE.
    """
    meta = create_dummy_metadata(scannable=False)
    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=False,
        metadata=meta,
        unscannable_reason="Solid black image"
    )

    assert report.final_assessment == AuthenticityClassification.UNSCANNABLE
    assert report.confidence_level == ConfidenceLevel.NOT_APPLICABLE
    assert report.quality.status == QualityStatus.UNSCANNABLE


def test_insufficient_forensic_evidence_available():
    """
    If no forensic model outputs are available, classification is INDETERMINATE with clear reason.
    """
    meta = create_dummy_metadata(scannable=True)
    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=None,
        local_forensics=None
    )

    assert report.final_assessment == AuthenticityClassification.INDETERMINATE
    assert report.agreement_state == AgreementState.INSUFFICIENT
    assert any("Insufficient forensic evidence was available" in df.finding for df in report.decision_factors)


# =========================================================================
# VIDEO TEMPORAL FUSION TESTS
# =========================================================================

def test_video_transient_anomaly_non_fatal():
    """
    CRITICAL RULE: Single isolated anomalous frame must NOT classify the entire video as fake.
    """
    meta = create_dummy_metadata(media_type=MediaType.VIDEO)
    temporal_res = TemporalForensicResult(
        available=True,
        status="SUCCESS",
        total_sampled_frames=10,
        analyzed_frames=10,
        failed_frames=0,
        sampling_rate_fps=1.0,
        global_temporal_mean=0.22,
        global_temporal_median=0.20,
        global_temporal_max=0.72,
        global_suspicious_frame_count=1,
        global_suspicious_frame_pct=10.0,
        local_temporal_mean_integrity=0.18,
        local_median_peak_evidence=0.25,
        local_max_peak_evidence=0.75,
        local_suspicious_frame_count=1,
        local_suspicious_frame_pct=10.0,
        temporal_consistency="STABLE",
        anomaly_behavior="TRANSIENT",
        timeline=[],
        subject_tracks=[],
        frames=[],
        representative_frame_urls=[],
        scope="VIDEO_TEMPORAL_FORENSICS"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=True,
        metadata=meta,
        temporal_forensics=temporal_res
    )

    # Must be INDETERMINATE or LIKELY_AUTHENTIC (not LIKELY_MANIPULATED / LIKELY_AI_GENERATED)
    assert report.final_assessment in [AuthenticityClassification.INDETERMINATE, AuthenticityClassification.LIKELY_AUTHENTIC]
    assert report.final_assessment != AuthenticityClassification.LIKELY_MANIPULATED


def test_video_persistent_anomaly_strong_verdict():
    """
    Persistent anomalies (>= 2 consecutive frames, > 30% frames) strengthen manipulation verdict.
    """
    meta = create_dummy_metadata(media_type=MediaType.VIDEO)
    temporal_res = TemporalForensicResult(
        available=True,
        status="SUCCESS",
        total_sampled_frames=10,
        analyzed_frames=10,
        failed_frames=0,
        sampling_rate_fps=1.0,
        global_temporal_mean=0.88,
        global_temporal_median=0.89,
        global_temporal_max=0.95,
        global_suspicious_frame_count=8,
        global_suspicious_frame_pct=80.0,
        local_temporal_mean_integrity=0.82,
        local_median_peak_evidence=0.85,
        local_max_peak_evidence=0.94,
        local_suspicious_frame_count=8,
        local_suspicious_frame_pct=80.0,
        temporal_consistency="CHANGING",
        anomaly_behavior="PERSISTENT",
        timeline=[],
        subject_tracks=[],
        frames=[],
        representative_frame_urls=[],
        scope="VIDEO_TEMPORAL_FORENSICS"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=True,
        metadata=meta,
        temporal_forensics=temporal_res
    )

    assert report.final_assessment in [AuthenticityClassification.LIKELY_AI_GENERATED, AuthenticityClassification.LIKELY_MANIPULATED]
    assert report.agreement_state == AgreementState.STRONG_AGREEMENT


def test_video_insufficient_valid_frames():
    """
    If valid analyzed frames are too few (< 60%), verdict is INDETERMINATE.
    """
    meta = create_dummy_metadata(media_type=MediaType.VIDEO)
    temporal_res = TemporalForensicResult(
        available=True,
        status="SUCCESS",
        total_sampled_frames=10,
        analyzed_frames=4,  # only 40% valid
        failed_frames=6,
        sampling_rate_fps=1.0,
        global_temporal_mean=0.85,
        global_suspicious_frame_count=3,
        global_suspicious_frame_pct=75.0,
        temporal_consistency="INSUFFICIENT_DATA",
        anomaly_behavior="NONE",
        timeline=[],
        subject_tracks=[],
        frames=[],
        representative_frame_urls=[],
        scope="VIDEO_TEMPORAL_FORENSICS"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.VIDEO,
        scannable=True,
        metadata=meta,
        temporal_forensics=temporal_res
    )

    assert report.final_assessment == AuthenticityClassification.INDETERMINATE
    assert any("Insufficient valid" in df.finding for df in report.decision_factors)


# =========================================================================
# SUBJECT EVIDENCE & DEMOGRAPHIC ETHICS
# =========================================================================

def test_subject_anomaly_overlap_attribution():
    """
    Tests cautious subject overlap attribution and demographic ethical naming.
    """
    meta = create_dummy_metadata()
    detections = [
        DetectionItem(id=1, class_name="person", class_id=0, category="person", confidence=0.92, bbox=[100, 100, 200, 300], face_detected=True, associated_face_id=1)
    ]
    faces = [
        FaceItem(face_id=1, confidence=0.95, bbox=[120, 110, 180, 170], approximate_age=28.0, appearance_based_gender_estimate="Male", associated_person_id=1)
    ]
    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        integrity_score=0.85,
        max_manipulation_score=0.88,
        reliability_score=0.80,
        reliability_tier="HIGH",
        suspicious_regions=[
            SuspiciousRegion(region_id=1, bbox=[120, 110, 60, 60], area_pixels=3600, mean_manipulation_score=0.80, peak_manipulation_score=0.88, evidence_level="HIGH")
        ],
        subject_associations=[
            SubjectForensicAssociation(
                subject_id=1,
                category="person",
                class_name="person",
                overlap_percentage=45.0,
                overlap_area_pixels=3600,
                local_evidence_level="HIGH",
                interpretation="Forensic anomaly overlaps this detected subject."
            )
        ],
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        detections=detections,
        faces=faces,
        local_forensics=local_res
    )

    assert report.subject_evidence.subject_count == 1
    assert report.subject_evidence.anomaly_overlap_count == 1
    assert any("Forensic anomalies overlap" in exp for exp in report.explanation)


def test_no_fabricated_values_preserves_nulls():
    """
    Verifies that unavailable metrics are preserved as None/null and not substituted with 0.0.
    """
    meta = create_dummy_metadata()
    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=None,
        local_forensics=None,
        temporal_forensics=None
    )

    assert report.global_evidence.synthetic_score is None
    assert report.local_evidence.peak_local_evidence is None
    assert report.local_evidence.integrity_score is None
    assert report.temporal_evidence is None


# =========================================================================
# END-TO-END PIPELINE SERVICE INTEGRATION
# =========================================================================

@pytest.mark.asyncio
async def test_image_service_end_to_end_fusion():
    """
    Verifies that ImageService.process_image_upload returns full Phase 6 assessment.
    """
    img = np.full((120, 120, 3), 128, dtype=np.uint8)
    cv2.circle(img, (60, 60), 30, (220, 220, 220), -1)
    _, encoded = cv2.imencode(".jpg", img)
    file_bytes = encoded.tobytes()

    response: AnalysisResponse = await ImageService.process_image_upload(file_bytes, "fusion_test_image.jpg")
    assert response.status == "success"
    assert response.scannable is True
    assert response.assessment is not None
    assert response.assessment.final_assessment in [
        AuthenticityClassification.LIKELY_AUTHENTIC,
        AuthenticityClassification.LIKELY_AI_GENERATED,
        AuthenticityClassification.LIKELY_MANIPULATED,
        AuthenticityClassification.UNKNOWN_SYNTHESIS,
        AuthenticityClassification.INDETERMINATE,
    ]
    assert response.assessment.confidence_level in [ConfidenceLevel.LOW, ConfidenceLevel.MEDIUM, ConfidenceLevel.HIGH]
    assert len(response.assessment.explanation) > 0


# =========================================================================
# PHASE 7.6: CORROBORATED IMAGE LOCAL MANIPULATION RULE TESTS
# =========================================================================

def test_phase76_corroborated_image_manipulation_success():
    """
    TEST 1: Known face-swap evidence:
    peak=0.9885 (>=0.70), forgery=0.9096 (>=0.70), reliability=HIGH, face overlap=81% (>=30%)
    Global synthetic is low (0.314 <= 0.35)
    Expected: LIKELY_MANIPULATED, PARTIAL_AGREEMENT, MEDIUM confidence
    """
    meta = create_dummy_metadata()
    global_res = GlobalForensicResult(
        available=True,
        model_name="UnivFD",
        model_version="1.0.0",
        classification=AuthenticityClassification.LIKELY_AUTHENTIC,
        synthetic_probability=0.3140,
        authentic_probability=0.6860,
        confidence=0.6860,
        reliability="MEDIUM",
        scope="WHOLE_IMAGE"
    )
    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        forgery_detection_score=0.9096,
        mean_manipulation_score=0.7487,
        max_manipulation_score=0.9885,
        reliability_score=0.9251,
        reliability_tier="HIGH",
        suspicious_regions=[
            SuspiciousRegion(
                region_id=1,
                bbox=[0, 0, 222, 256],
                area_pixels=52629,
                mean_manipulation_score=0.8519,
                peak_manipulation_score=0.9885,
                evidence_level="HIGH"
            )
        ],
        subject_associations=[
            SubjectForensicAssociation(
                subject_id=1,
                category="person",
                class_name="person",
                overlap_percentage=81.0,
                overlap_area_pixels=52864,
                local_evidence_level="HIGH",
                interpretation="Forensic anomaly overlaps this detected person by 81.0%."
            )
        ],
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=global_res,
        local_forensics=local_res
    )

    assert report.final_assessment == AuthenticityClassification.LIKELY_MANIPULATED
    assert report.agreement_state == AgreementState.PARTIAL_AGREEMENT
    assert report.confidence_level == ConfidenceLevel.MEDIUM
    assert any("Corroborated localized" in f.finding or "Corroborated Local Manipulation" in f.source for f in report.decision_factors)


def test_phase76_corroborated_fails_when_forgery_score_low():
    """
    TEST 2: High peak (0.95), HIGH reliability, 80% face overlap, but LOW forgery score (0.45 < 0.70).
    Expected: Generic Case C INDETERMINATE, CONFLICTING, LOW confidence
    """
    meta = create_dummy_metadata()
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
        forgery_detection_score=0.45,
        mean_manipulation_score=0.50,
        max_manipulation_score=0.95,
        reliability_score=0.88,
        reliability_tier="HIGH",
        suspicious_regions=[
            SuspiciousRegion(
                region_id=1,
                bbox=[10, 10, 50, 50],
                area_pixels=2500,
                mean_manipulation_score=0.80,
                peak_manipulation_score=0.95,
                evidence_level="HIGH"
            )
        ],
        subject_associations=[
            SubjectForensicAssociation(
                subject_id=1,
                category="person",
                class_name="person",
                overlap_percentage=80.0,
                overlap_area_pixels=2500,
                local_evidence_level="HIGH",
                interpretation="Forensic anomaly overlaps this detected person."
            )
        ],
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=global_res,
        local_forensics=local_res
    )

    assert report.final_assessment == AuthenticityClassification.INDETERMINATE
    assert report.agreement_state == AgreementState.CONFLICTING
    assert report.confidence_level == ConfidenceLevel.LOW


def test_phase76_corroborated_fails_when_face_overlap_low():
    """
    TEST 3: High peak (0.95), high forgery (0.88), HIGH reliability, but face overlap (15% < 30%).
    Expected: Generic Case C INDETERMINATE, CONFLICTING, LOW confidence
    """
    meta = create_dummy_metadata()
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
        forgery_detection_score=0.88,
        mean_manipulation_score=0.50,
        max_manipulation_score=0.95,
        reliability_score=0.88,
        reliability_tier="HIGH",
        suspicious_regions=[
            SuspiciousRegion(
                region_id=1,
                bbox=[10, 10, 50, 50],
                area_pixels=2500,
                mean_manipulation_score=0.80,
                peak_manipulation_score=0.95,
                evidence_level="HIGH"
            )
        ],
        subject_associations=[
            SubjectForensicAssociation(
                subject_id=1,
                category="person",
                class_name="person",
                overlap_percentage=15.0,
                overlap_area_pixels=500,
                local_evidence_level="LOW",
                interpretation="Minor overlap."
            )
        ],
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=global_res,
        local_forensics=local_res
    )

    assert report.final_assessment == AuthenticityClassification.INDETERMINATE
    assert report.agreement_state == AgreementState.CONFLICTING
    assert report.confidence_level == ConfidenceLevel.LOW


def test_phase76_corroborated_fails_when_reliability_not_high():
    """
    TEST 4: High peak (0.95), high forgery (0.88), 80% face overlap, but reliability is MEDIUM.
    Expected: Generic Case C INDETERMINATE, CONFLICTING, LOW confidence
    """
    meta = create_dummy_metadata()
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
        forgery_detection_score=0.88,
        mean_manipulation_score=0.50,
        max_manipulation_score=0.95,
        reliability_score=0.55,
        reliability_tier="MEDIUM",
        suspicious_regions=[
            SuspiciousRegion(
                region_id=1,
                bbox=[10, 10, 50, 50],
                area_pixels=2500,
                mean_manipulation_score=0.80,
                peak_manipulation_score=0.95,
                evidence_level="HIGH"
            )
        ],
        subject_associations=[
            SubjectForensicAssociation(
                subject_id=1,
                category="person",
                class_name="person",
                overlap_percentage=80.0,
                overlap_area_pixels=2500,
                local_evidence_level="HIGH",
                interpretation="Forensic anomaly overlaps this detected person."
            )
        ],
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=global_res,
        local_forensics=local_res
    )

    assert report.final_assessment == AuthenticityClassification.INDETERMINATE
    assert report.agreement_state == AgreementState.CONFLICTING
    assert report.confidence_level == ConfidenceLevel.LOW


def test_phase76_case_c_unaffected_when_no_associations():
    """
    TEST 5: Existing Case C with no subject associations remains INDETERMINATE.
    """
    meta = create_dummy_metadata()
    global_res = GlobalForensicResult(
        available=True,
        model_name="UnivFD",
        model_version="1.0.0",
        classification=AuthenticityClassification.LIKELY_AUTHENTIC,
        synthetic_probability=0.10,
        authentic_probability=0.90,
        confidence=0.90,
        reliability="HIGH",
        scope="WHOLE_IMAGE"
    )
    local_res = LocalForensicResult(
        available=True,
        status="SUCCESS",
        model_name="TruFor",
        model_version="CVPR2023",
        forgery_detection_score=0.95,
        mean_manipulation_score=0.70,
        max_manipulation_score=0.98,
        reliability_score=0.90,
        reliability_tier="HIGH",
        suspicious_regions=[
            SuspiciousRegion(
                region_id=1,
                bbox=[10, 10, 50, 50],
                area_pixels=2500,
                mean_manipulation_score=0.85,
                peak_manipulation_score=0.98,
                evidence_level="HIGH"
            )
        ],
        subject_associations=[],
        scope="LOCAL_MANIPULATION_LOCALIZATION"
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=global_res,
        local_forensics=local_res
    )

    assert report.final_assessment == AuthenticityClassification.INDETERMINATE
    assert report.agreement_state == AgreementState.CONFLICTING
    assert report.confidence_level == ConfidenceLevel.LOW
