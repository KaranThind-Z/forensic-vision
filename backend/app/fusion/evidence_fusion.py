import pickle
from pathlib import Path
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import settings
from app.core.logging_config import logger

USE_FINETUNED_HEAD: bool = getattr(settings, "USE_FINETUNED_HEAD", False)
_CACHED_FUSION_HEAD = None
_HEAD_LOAD_ATTEMPTED = False


def _get_finetuned_head():
    global _CACHED_FUSION_HEAD, _HEAD_LOAD_ATTEMPTED
    if _HEAD_LOAD_ATTEMPTED:
        return _CACHED_FUSION_HEAD
    _HEAD_LOAD_ATTEMPTED = True
    head_path_str = getattr(settings, "FUSION_HEAD_PATH", "models/forensic/fusion_head_v3.pkl")
    head_path = Path(head_path_str)
    if not head_path.is_absolute():
        candidate_1 = Path(getattr(settings, "BASE_DIR", Path.cwd())) / head_path_str
        candidate_2 = Path(__file__).resolve().parent.parent.parent / head_path_str
        if candidate_1.exists():
            head_path = candidate_1
        elif candidate_2.exists():
            head_path = candidate_2
    if head_path.exists():
        try:
            with open(head_path, "rb") as f:
                _CACHED_FUSION_HEAD = pickle.load(f)
            logger.info(f"[EvidenceFusionEngine] Loaded fine-tuned fusion head from {head_path}")
        except Exception as e:
            logger.warning(f"[EvidenceFusionEngine] Failed to load fusion head from {head_path}: {e}")
            _CACHED_FUSION_HEAD = None
    else:
        logger.warning(f"[EvidenceFusionEngine] Fusion head file not found at {head_path}")
        _CACHED_FUSION_HEAD = None
    return _CACHED_FUSION_HEAD
from app.schemas.analysis import (
    AgreementState,
    AnalysisResponse,
    AuthenticityClassification,
    ConfidenceLevel,
    DecisionFactor,
    DetectionItem,
    EvidenceItem,
    EvidenceStrength,
    FaceItem,
    FinalAssessmentReport,
    FrequencyEvidenceSummary,
    FrequencyForensicResult,
    GlobalEvidenceSummary,
    GlobalForensicResult,
    LocalAnomalyStrength,
    LocalEvidenceSummary,
    LocalForensicResult,
    MediaMetadata,
    MediaType,
    QualityEvidenceSummary,
    QualityStatus,
    SubjectEvidenceSummary,
    SubjectForensicAssociation,
    SubjectTrack,
    SuspiciousRegion,
    TemporalEvidenceSummary,
    TemporalForensicResult,
    ManipulatedObjectItem,
)
from app.services.quality_router import COMPRESSION_PROFILES




class EvidenceFusionEngine:
    """
    Explainable Evidence Fusion & Final Media Assessment Engine.
    
    Synthesizes signals from media validation/quality, YOLO26 content detection,
    InsightFace demographic analysis, UnivFD global synthetic detection,
    TruFor local manipulation localization, and video temporal consistency.
    
    PRINCIPLES & CONSTRAINTS:
    1. Zero Score Averaging: UnivFD and TruFor measure fundamentally different phenomena.
    2. Explicit Disagreement & Conflict Handling: Case C (Global authentic + Local strong) -> INDETERMINATE.
    3. Non-Fatal Video Heuristics: A single transient anomaly frame does not determine a fake verdict.
    4. Categorical Confidence: Outputs HIGH, MEDIUM, LOW (no fabricated calibrated percentages).
    5. Ethical Phrasing: Strictly 'appearance-based gender estimate' and 'Forensic anomaly overlaps this tracked subject'.
    6. Complete Audit Trail: Generates structured DecisionFactor records for explainability.
    """
    @staticmethod

    def evaluate_global_evidence(forensics: Optional[GlobalForensicResult]) -> GlobalEvidenceSummary:
        if forensics is None or not forensics.available:
            return GlobalEvidenceSummary(
                synthetic_score=None,
                classification=None,
                strength=EvidenceStrength.NONE,
                reliability="LOW",
                available=False
            )

        synth = forensics.synthetic_probability
        # Application Heuristic categorization
        if synth >= settings.FORENSIC_GLOBAL_SYNTHETIC_THRESHOLD:
            strength = EvidenceStrength.STRONG
        elif synth <= settings.FORENSIC_GLOBAL_AUTHENTIC_THRESHOLD:
            # Low synthetic likelihood = strong authentic signal / none synthetic
            strength = EvidenceStrength.NONE
        elif synth >= 0.50:
            strength = EvidenceStrength.MODERATE
        else:
            strength = EvidenceStrength.WEAK

        return GlobalEvidenceSummary(
            synthetic_score=round(synth, 4),
            classification=forensics.classification.value if forensics.classification else None,
            strength=strength,
            reliability=forensics.reliability,
            available=True
        )

    @staticmethod
    def evaluate_local_evidence(local_forensics: Optional[LocalForensicResult]) -> LocalEvidenceSummary:
        if local_forensics is None or not local_forensics.available or local_forensics.status != "SUCCESS":
            return LocalEvidenceSummary(
                forgery_detection_score=None,
                integrity_score=None,
                peak_local_evidence=None,
                mean_local_evidence=None,
                suspicious_pixel_coverage=None,
                suspicious_region_count=0,
                strength=LocalAnomalyStrength.NO_LOCAL_ANOMALY,
                reliability="LOW",
                available=False
            )

        peak = local_forensics.max_manipulation_score or 0.0
        mean = local_forensics.mean_manipulation_score or 0.0
        regions = local_forensics.suspicious_regions or []
        region_count = len(regions)
        high_evidence_regions = [r for r in regions if r.evidence_level == "HIGH"]

        # Approximate pixel coverage from suspicious regions
        total_suspicious_px = sum(r.area_pixels for r in regions)
        coverage_pct = 0.0
        if region_count > 0 and total_suspicious_px > 0:
            coverage_pct = min(100.0, (total_suspicious_px / 500000.0) * 100.0)

        # Application Heuristic Categorization
        if peak >= settings.LOCAL_ANOMALY_STRONG_THRESHOLD and (len(high_evidence_regions) > 0 or total_suspicious_px >= 250):
            strength = LocalAnomalyStrength.STRONG_LOCAL_ANOMALY
        elif peak >= settings.LOCAL_ANOMALY_MODERATE_THRESHOLD or region_count >= 2:
            strength = LocalAnomalyStrength.MODERATE_LOCAL_ANOMALY
        elif peak >= settings.LOCAL_ANOMALY_WEAK_THRESHOLD or region_count == 1:
            strength = LocalAnomalyStrength.WEAK_LOCAL_ANOMALY
        else:
            strength = LocalAnomalyStrength.NO_LOCAL_ANOMALY

        forgery_score = local_forensics.forgery_detection_score if local_forensics.forgery_detection_score is not None else local_forensics.integrity_score

        return LocalEvidenceSummary(
            forgery_detection_score=round(forgery_score, 4) if forgery_score is not None else None,
            integrity_score=round(forgery_score, 4) if forgery_score is not None else None,
            peak_local_evidence=round(peak, 4),
            mean_local_evidence=round(mean, 4),
            suspicious_pixel_coverage=round(coverage_pct, 2) if region_count > 0 else 0.0,
            suspicious_region_count=region_count,
            strength=strength,
            reliability=local_forensics.reliability_tier,
            available=True
        )

    @staticmethod
    def evaluate_temporal_evidence(temporal_forensics: Optional[TemporalForensicResult]) -> Optional[TemporalEvidenceSummary]:
        if temporal_forensics is None or not temporal_forensics.available:
            return None

        total_sampled = temporal_forensics.total_sampled_frames
        analyzed = temporal_forensics.analyzed_frames
        valid_pct = (analyzed / max(1, total_sampled)) * 100.0 if total_sampled > 0 else 0.0

        behavior = temporal_forensics.anomaly_behavior
        is_persistent = behavior == "PERSISTENT"
        is_intermittent = behavior == "INTERMITTENT"
        is_transient = behavior == "TRANSIENT"

        return TemporalEvidenceSummary(
            suspicious_frame_percentage=round(temporal_forensics.local_suspicious_frame_pct, 1),
            global_temporal_mean=round(temporal_forensics.global_temporal_mean, 4) if temporal_forensics.global_temporal_mean is not None else None,
            global_temporal_median=round(temporal_forensics.global_temporal_median, 4) if temporal_forensics.global_temporal_median is not None else None,
            local_temporal_mean=round(temporal_forensics.local_median_peak_evidence, 4) if temporal_forensics.local_median_peak_evidence is not None else None,
            local_temporal_median=round(temporal_forensics.local_max_peak_evidence, 4) if temporal_forensics.local_max_peak_evidence is not None else None,
            persistent_anomaly=is_persistent,
            intermittent_anomaly=is_intermittent,
            transient_anomaly=is_transient,
            temporal_consistency=temporal_forensics.temporal_consistency,
            valid_frame_percentage=round(valid_pct, 1),
            available=True
        )

    @staticmethod
    def evaluate_frequency_evidence(frequency_forensics: Optional[FrequencyForensicResult]) -> FrequencyEvidenceSummary:
        if frequency_forensics is None or not frequency_forensics.available or frequency_forensics.status != "SUCCESS":
            return FrequencyEvidenceSummary(
                frequency_score=None,
                calibrated_score=None,
                grid_artifact_detected=False,
                spectral_bands=None,
                strength=EvidenceStrength.NONE,
                reliability="LOW",
                available=False
            )

        f_score = frequency_forensics.frequency_score
        cal_score = frequency_forensics.calibrated_score if frequency_forensics.calibrated_score is not None else f_score

        if cal_score >= 0.70 or frequency_forensics.grid_artifact_detected:
            strength = EvidenceStrength.STRONG
        elif cal_score >= 0.50:
            strength = EvidenceStrength.MODERATE
        elif cal_score <= 0.30:
            strength = EvidenceStrength.NONE
        else:
            strength = EvidenceStrength.WEAK

        return FrequencyEvidenceSummary(
            frequency_score=round(f_score, 4),
            calibrated_score=round(cal_score, 4),
            grid_artifact_detected=frequency_forensics.grid_artifact_detected,
            spectral_bands=frequency_forensics.spectral_bands,
            strength=strength,
            reliability=frequency_forensics.reliability,
            available=True
        )

    @staticmethod
    def evaluate_subject_evidence(
        detections: List[DetectionItem],
        faces: List[FaceItem],
        tracks: Optional[List[SubjectTrack]] = None,
        associations: Optional[List[SubjectForensicAssociation]] = None
    ) -> SubjectEvidenceSummary:
        types = sorted(list(set(d.category for d in detections)))
        avg_conf = float(np.mean([d.confidence for d in detections])) if detections else None
        
        overlap_count = 0
        if associations:
            overlap_count = sum(1 for a in associations if a.overlap_percentage > 0)
        elif tracks:
            overlap_count = sum(1 for t in tracks if t.anomaly_overlap_frames > 0)

        track_summary = None
        if tracks:
            person_tracks = sum(1 for t in tracks if t.category == "person")
            track_summary = f"{len(tracks)} tracked subject(s) ({person_tracks} people) across timeline"

        return SubjectEvidenceSummary(
            subject_count=len(detections),
            subject_types=types,
            detection_confidence_mean=round(avg_conf, 3) if avg_conf is not None else None,
            face_visibility_count=len(faces),
            anomaly_overlap_count=overlap_count,
            track_persistence_summary=track_summary
        )

    @staticmethod
    def evaluate_quality_evidence(
        metadata: MediaMetadata,
        scannable: bool,
        reason: Optional[str] = None,
        temporal_summary: Optional[TemporalEvidenceSummary] = None
    ) -> QualityEvidenceSummary:
        if not scannable:
            return QualityEvidenceSummary(
                scannable=False,
                resolution=f"{metadata.width}x{metadata.height}" if metadata.width and metadata.height else None,
                blur=metadata.quality_metrics.blur_score if metadata.quality_metrics else None,
                brightness=metadata.quality_metrics.brightness if metadata.quality_metrics else None,
                information_content=False,
                valid_frame_ratio=0.0,
                status=QualityStatus.UNSCANNABLE
            )

        qm = metadata.quality_metrics
        blur_val = qm.blur_score if qm else None
        bright_val = qm.brightness if qm else None

        valid_ratio = 1.0
        if temporal_summary and temporal_summary.valid_frame_percentage is not None:
            valid_ratio = temporal_summary.valid_frame_percentage / 100.0

        if valid_ratio < 0.60 or (blur_val is not None and blur_val < 15.0) or (bright_val is not None and (bright_val < 25.0 or bright_val > 230.0)):
            status = QualityStatus.POOR
        elif (blur_val is not None and blur_val < 30.0) or (bright_val is not None and (bright_val < 45.0 or bright_val > 215.0)):
            status = QualityStatus.LIMITED
        else:
            status = QualityStatus.GOOD

        res_str = f"{metadata.width}x{metadata.height}" if metadata.width and metadata.height else None
        comp_tier = qm.compression_tier if qm else None
        comp_prof = COMPRESSION_PROFILES.get(comp_tier) if comp_tier else None

        return QualityEvidenceSummary(
            scannable=True,
            resolution=res_str,
            blur=round(blur_val, 1) if blur_val is not None else None,
            brightness=round(bright_val, 1) if bright_val is not None else None,
            information_content=qm.has_meaningful_content if qm else True,
            valid_frame_ratio=round(valid_ratio, 2),
            status=status,
            compression_tier=comp_tier,
            compression_profile=comp_prof,
        )

    @staticmethod
    def calculate_agreement_state(
        global_ev: GlobalEvidenceSummary,
        local_ev: LocalEvidenceSummary,
        temporal_ev: Optional[TemporalEvidenceSummary] = None,
        associations: Optional[List[SubjectForensicAssociation]] = None
    ) -> AgreementState:
        # Video temporal agreement consideration
        if temporal_ev is not None and temporal_ev.available:
            if temporal_ev.valid_frame_percentage < 50.0:
                return AgreementState.INSUFFICIENT
            g_synth = (temporal_ev.global_temporal_mean or 0.0) >= settings.FORENSIC_GLOBAL_SYNTHETIC_THRESHOLD or (global_ev.synthetic_score or 0.0) >= settings.FORENSIC_GLOBAL_SYNTHETIC_THRESHOLD
            g_auth = (temporal_ev.global_temporal_mean or 0.0) <= settings.FORENSIC_GLOBAL_AUTHENTIC_THRESHOLD and (global_ev.synthetic_score is None or global_ev.synthetic_score <= settings.FORENSIC_GLOBAL_AUTHENTIC_THRESHOLD)
            l_anom = (temporal_ev.local_temporal_mean or 0.0) >= 0.55 or (temporal_ev.local_temporal_median or 0.0) >= 0.65 or local_ev.strength in [LocalAnomalyStrength.STRONG_LOCAL_ANOMALY, LocalAnomalyStrength.MODERATE_LOCAL_ANOMALY]
            l_none = not temporal_ev.persistent_anomaly and (temporal_ev.local_temporal_median or 0.0) < 0.40 and local_ev.strength == LocalAnomalyStrength.NO_LOCAL_ANOMALY

            if (g_synth or l_anom) and temporal_ev.persistent_anomaly:
                return AgreementState.STRONG_AGREEMENT
            if g_auth and l_none and temporal_ev.temporal_consistency == "STABLE":
                return AgreementState.STRONG_AGREEMENT
            if g_auth and l_anom and temporal_ev.persistent_anomaly:
                return AgreementState.CONFLICTING
            return AgreementState.PARTIAL_AGREEMENT

        if not global_ev.available and not local_ev.available:
            return AgreementState.INSUFFICIENT

        g_synth = (global_ev.synthetic_score or 0.0) >= settings.FORENSIC_GLOBAL_SYNTHETIC_THRESHOLD
        g_auth = (global_ev.synthetic_score or 0.0) <= settings.FORENSIC_GLOBAL_AUTHENTIC_THRESHOLD
        
        l_anom = local_ev.strength in [LocalAnomalyStrength.STRONG_LOCAL_ANOMALY, LocalAnomalyStrength.MODERATE_LOCAL_ANOMALY]
        l_none = local_ev.strength == LocalAnomalyStrength.NO_LOCAL_ANOMALY

        is_corroborated_manipulation = (
            local_ev.available and
            (local_ev.peak_local_evidence is not None and local_ev.peak_local_evidence >= 0.70) and
            (local_ev.forgery_detection_score is not None and local_ev.forgery_detection_score >= 0.70) and
            local_ev.reliability == "HIGH" and
            associations is not None and
            any(a.overlap_percentage >= 30.0 for a in associations)
        )

        if g_synth and l_anom:
            return AgreementState.STRONG_AGREEMENT
        elif g_auth and l_none:
            return AgreementState.STRONG_AGREEMENT
        elif is_corroborated_manipulation:
            return AgreementState.PARTIAL_AGREEMENT
        elif (g_auth and l_anom) or (g_synth and l_none and local_ev.available and local_ev.reliability == "HIGH"):
            return AgreementState.CONFLICTING
        elif global_ev.strength in [EvidenceStrength.WEAK, EvidenceStrength.MODERATE] or local_ev.strength == LocalAnomalyStrength.WEAK_LOCAL_ANOMALY:
            return AgreementState.PARTIAL_AGREEMENT
        else:
            return AgreementState.PARTIAL_AGREEMENT

    @staticmethod
    def determine_verdict_and_factors(
        media_type: MediaType,
        global_ev: GlobalEvidenceSummary,
        local_ev: LocalEvidenceSummary,
        temporal_ev: Optional[TemporalEvidenceSummary],
        quality_ev: QualityEvidenceSummary,
        subject_ev: Optional[SubjectEvidenceSummary] = None,
        associations: Optional[List[SubjectForensicAssociation]] = None
    ) -> Tuple[AuthenticityClassification, List[DecisionFactor], str]:
        factors: List[DecisionFactor] = []

        if not quality_ev.scannable:
            factors.append(DecisionFactor(
                source="Quality Gate",
                finding="Media failed scannability inspection",
                influence="negative"
            ))
            return AuthenticityClassification.UNSCANNABLE, factors, "Media is unscannable for automated forensic inspection."

        # Check if any forensic module executed
        has_forensics = global_ev.available or local_ev.available or (temporal_ev is not None and temporal_ev.available)
        if not has_forensics:
            factors.append(DecisionFactor(
                source="Forensic Pipeline",
                finding="Insufficient forensic evidence was available",
                influence="neutral"
            ))
            return AuthenticityClassification.INDETERMINATE, factors, "Insufficient forensic evidence was available."

        # Global Factor (if available from image or video)
        if global_ev.available and global_ev.synthetic_score is not None:
            synth_score = global_ev.synthetic_score
            if synth_score >= settings.FORENSIC_GLOBAL_SYNTHETIC_THRESHOLD:
                factors.append(DecisionFactor(
                    source="UnivFD Global",
                    finding=f"Strong whole-image synthetic likelihood ({synth_score*100:.1f}%)",
                    influence="positive"
                ))
            elif synth_score <= settings.FORENSIC_GLOBAL_AUTHENTIC_THRESHOLD:
                factors.append(DecisionFactor(
                    source="UnivFD Global",
                    finding=f"Low whole-image synthetic likelihood ({synth_score*100:.1f}%)",
                    influence="negative"
                ))
            else:
                factors.append(DecisionFactor(
                    source="UnivFD Global",
                    finding=f"Indeterminate synthetic likelihood ({synth_score*100:.1f}%)",
                    influence="neutral"
                ))

        # Local Factor (if available from image)
        if local_ev.available and local_ev.peak_local_evidence is not None:
            if local_ev.strength == LocalAnomalyStrength.STRONG_LOCAL_ANOMALY:
                factors.append(DecisionFactor(
                    source="TruFor Local",
                    finding=f"Strong localized pixel tampering anomaly (peak evidence: {local_ev.peak_local_evidence:.2f}, {local_ev.suspicious_region_count} region(s))",
                    influence="positive"
                ))
            elif local_ev.strength == LocalAnomalyStrength.MODERATE_LOCAL_ANOMALY:
                factors.append(DecisionFactor(
                    source="TruFor Local",
                    finding=f"Moderate localized anomaly (peak evidence: {local_ev.peak_local_evidence:.2f})",
                    influence="positive"
                ))
            elif local_ev.strength == LocalAnomalyStrength.WEAK_LOCAL_ANOMALY:
                factors.append(DecisionFactor(
                    source="TruFor Local",
                    finding=f"Weak isolated localized anomaly (peak evidence: {local_ev.peak_local_evidence:.2f})",
                    influence="neutral"
                ))
            else:
                factors.append(DecisionFactor(
                    source="TruFor Local",
                    finding="No substantial localized manipulation anomaly detected",
                    influence="negative"
                ))

        # VIDEO EVALUATION PATH
        if media_type == MediaType.VIDEO and temporal_ev is not None and temporal_ev.available:
            if temporal_ev.valid_frame_percentage < (settings.CONFIDENCE_MIN_VALID_FRAME_RATIO * 100.0):
                factors.append(DecisionFactor(
                    source="Video Sampling",
                    finding=f"Insufficient valid frames analyzed ({temporal_ev.valid_frame_percentage:.1f}% valid)",
                    influence="neutral"
                ))
                return AuthenticityClassification.INDETERMINATE, factors, "Insufficient valid video frames were available for a reliable temporal assessment."

            behavior_name = "TRANSIENT" if temporal_ev.transient_anomaly else ("PERSISTENT" if temporal_ev.persistent_anomaly else ("INTERMITTENT" if temporal_ev.intermittent_anomaly else "NONE"))
            factors.append(DecisionFactor(
                source="Video Temporal",
                finding=f"Temporal consistency trajectory: {temporal_ev.temporal_consistency} (behavior: {behavior_name})",
                influence="positive" if temporal_ev.persistent_anomaly else ("neutral" if temporal_ev.transient_anomaly else "negative")
            ))

            g_mean = temporal_ev.global_temporal_mean if temporal_ev.global_temporal_mean is not None else (global_ev.synthetic_score or 0.0)

            # Video Fusion Cases (TruFor excluded from video verdict path to eliminate compression false alarms)
            # 1. Whole-frame synthetic generation priority (Strong global synthetic / GenD signal)
            if g_mean >= settings.FORENSIC_GLOBAL_SYNTHETIC_THRESHOLD:
                return AuthenticityClassification.LIKELY_AI_GENERATED, factors, "Consistent whole-image synthetic markers and supporting forensic evidence detected across video timeline."

            # 2. Single isolated transient anomaly -> INDETERMINATE with cautious note
            if temporal_ev.transient_anomaly:
                return AuthenticityClassification.INDETERMINATE, factors, "Single isolated transient anomaly observed; insufficient evidence to establish persistent manipulation."

            # 3. Authentic Baseline (Low global synthesis)
            if g_mean <= settings.FORENSIC_GLOBAL_AUTHENTIC_THRESHOLD and not temporal_ev.persistent_anomaly:
                return AuthenticityClassification.LIKELY_AUTHENTIC, factors, "Video exhibits consistent authentic characteristics across sampled frames with no persistent anomalies."

            return AuthenticityClassification.INDETERMINATE, factors, "Temporal forensic evidence is mixed or indeterminate across evaluation modules."



        # IMAGE EVALUATION PATH (Cases A - G)
        g_synth = global_ev.strength == EvidenceStrength.STRONG
        g_auth = global_ev.strength == EvidenceStrength.NONE and (global_ev.synthetic_score is not None and global_ev.synthetic_score <= settings.FORENSIC_GLOBAL_AUTHENTIC_THRESHOLD)
        g_ind = global_ev.strength in [EvidenceStrength.WEAK, EvidenceStrength.MODERATE]

        l_strong = local_ev.strength == LocalAnomalyStrength.STRONG_LOCAL_ANOMALY
        l_mod = local_ev.strength == LocalAnomalyStrength.MODERATE_LOCAL_ANOMALY
        l_weak = local_ev.strength == LocalAnomalyStrength.WEAK_LOCAL_ANOMALY
        l_none = local_ev.strength == LocalAnomalyStrength.NO_LOCAL_ANOMALY

        # Check Corroborated Local Manipulation conditions (4-point strict gate):
        # 1. TruFor peak localization >= 0.70
        # 2. TruFor forgery_detection_score >= 0.70
        # 3. TruFor reliability tier == HIGH
        # 4. At least one suspicious region overlaps a detected face or person/subject by >= 30%
        has_subject_overlap_30 = (
            associations is not None and
            any(a.overlap_percentage >= 30.0 for a in associations)
        )
        is_corroborated_manipulation = (
            local_ev.available and
            (local_ev.peak_local_evidence is not None and local_ev.peak_local_evidence >= 0.70) and
            (local_ev.forgery_detection_score is not None and local_ev.forgery_detection_score >= 0.70) and
            local_ev.reliability == "HIGH" and
            has_subject_overlap_30
        )

        # CASE A: Global STRONG + Local STRONG -> LIKELY_AI_GENERATED / LIKELY_MANIPULATED
        if g_synth and l_strong:
            return AuthenticityClassification.LIKELY_AI_GENERATED, factors, "Strong global synthetic indicators combined with high-evidence localized manipulation anomalies."

        # CASE B: Global STRONG + Local WEAK / NONE -> LIKELY_AI_GENERATED
        if g_synth and (l_weak or l_none or l_mod):
            return AuthenticityClassification.LIKELY_AI_GENERATED, factors, "Strong whole-image synthetic generation markers detected."

        # CORROBORATED LOCAL MANIPULATION RULE:
        # High-evidence localized tampering confirmed by multi-head TruFor (peak >= 0.70, forgery score >= 0.70, HIGH reliability)
        # with substantial spatial overlap (>= 30%) on detected face/subject, even when whole-image synthetic background evidence is weak.
        if is_corroborated_manipulation:
            factors.append(DecisionFactor(
                source="Corroborated Local Manipulation",
                finding=f"Corroborated localized tampering (peak evidence: {local_ev.peak_local_evidence:.2f}, forgery score: {local_ev.forgery_detection_score:.2f}) overlapping detected subject/face with HIGH reliability",
                influence="positive"
            ))
            return AuthenticityClassification.LIKELY_MANIPULATED, factors, "Corroborated localized manipulation detected: high peak tampering, elevated forgery score, HIGH reliability, and spatial overlap with detected subject/face."

        # CASE C: Global AUTHENTIC + Local STRONG (>70% evidence) -> Forensic Conflict Resolution: LIKELY_MANIPULATED
        if g_auth and (l_strong or (local_ev.available and local_ev.peak_local_evidence is not None and local_ev.peak_local_evidence >= 0.70 and local_ev.reliability != "LOW")):
            factors.append(DecisionFactor(
                source="Forensic Conflict Resolution",
                finding=f"Global synthetic score indicates authentic ({global_ev.synthetic_score*100:.1f}%), but TruFor detected strong local manipulation evidence ({local_ev.peak_local_evidence*100:.1f}% >= 70.0%). Forensic First hierarchy overrides global score.",
                influence="positive"
            ))
            return AuthenticityClassification.LIKELY_MANIPULATED, factors, "Forensic Conflict Resolution: Strong localized pixel tampering anomalies (>70% evidence) detected by TruFor override authentic global score."

        # CASE D: Global AUTHENTIC + Local MODERATE -> INDETERMINATE
        if g_auth and l_mod:
            return AuthenticityClassification.INDETERMINATE, factors, "Moderate localized anomalies observed against an authentic global background; evidence is conflicting and inconclusive."

        # CASE E: Global AUTHENTIC + Local WEAK -> LIKELY_AUTHENTIC (with cautionary note)
        if g_auth and l_weak:
            return AuthenticityClassification.LIKELY_AUTHENTIC, factors, "Media exhibits predominantly authentic characteristics with only minor, isolated background noise fluctuations."

        # CASE G: Global AUTHENTIC + Local NONE -> LIKELY_AUTHENTIC
        if g_auth and l_none:
            return AuthenticityClassification.LIKELY_AUTHENTIC, factors, "Consistent authentic forensic signals observed across both global representations and localized noise patterns."

        # CASE F: Global INDETERMINATE + Local INDETERMINATE/WEAK -> INDETERMINATE
        if g_ind or (not g_synth and not g_auth):
            if l_strong:
                return AuthenticityClassification.LIKELY_MANIPULATED, factors, "Localized pixel manipulation anomalies detected."
            return AuthenticityClassification.INDETERMINATE, factors, "Available forensic evidence is weak or inconclusive across evaluation modules."

        return AuthenticityClassification.INDETERMINATE, factors, "Forensic signals are indeterminate."

    @staticmethod
    def calculate_confidence_level(
        agreement: AgreementState,
        quality: QualityEvidenceSummary,
        global_ev: GlobalEvidenceSummary,
        local_ev: LocalEvidenceSummary,
        temporal_ev: Optional[TemporalEvidenceSummary] = None
    ) -> ConfidenceLevel:
        if not quality.scannable:
            return ConfidenceLevel.NOT_APPLICABLE

        if agreement == AgreementState.INSUFFICIENT or quality.status == QualityStatus.POOR:
            return ConfidenceLevel.LOW

        if agreement == AgreementState.CONFLICTING:
            return ConfidenceLevel.LOW

        if agreement == AgreementState.STRONG_AGREEMENT and quality.status == QualityStatus.GOOD:
            if temporal_ev is not None and temporal_ev.valid_frame_percentage < 80.0:
                return ConfidenceLevel.MEDIUM
            if global_ev.reliability == "HIGH" or local_ev.reliability == "HIGH":
                return ConfidenceLevel.HIGH
            return ConfidenceLevel.MEDIUM

        if agreement == AgreementState.PARTIAL_AGREEMENT:
            if quality.status == QualityStatus.GOOD and (global_ev.strength == EvidenceStrength.STRONG or local_ev.strength == LocalAnomalyStrength.STRONG_LOCAL_ANOMALY):
                return ConfidenceLevel.MEDIUM
            return ConfidenceLevel.LOW

        return ConfidenceLevel.LOW

    @staticmethod
    def generate_explanation(
        verdict: AuthenticityClassification,
        confidence: ConfidenceLevel,
        agreement: AgreementState,
        global_ev: GlobalEvidenceSummary,
        local_ev: LocalEvidenceSummary,
        temporal_ev: Optional[TemporalEvidenceSummary],
        subject_ev: SubjectEvidenceSummary,
        quality_ev: QualityEvidenceSummary
    ) -> Tuple[List[str], List[str], List[str]]:
        explanation: List[str] = []
        warnings: List[str] = []
        limitations: List[str] = []

        limitations.append("Automated forensic analysis provides probabilistic evidence and cannot establish authenticity or manipulation with absolute certainty.")
        limitations.append("Thresholds used for evidence strength classification are application heuristics and not scientifically proven calibration boundaries.")
        limitations.append("Re-encoding, extreme compression, or aggressive social media filtering can attenuate sensor noise patterns and introduce artifact ambiguity.")

        if not quality_ev.scannable:
            explanation.append("The media failed input quality and scannability validation.")
            explanation.append("Forensic models were not executed to prevent generating misleading or fabricated assessments.")
            return explanation, warnings, limitations

        # Contextual explanation for localized deepfakes
        if verdict == AuthenticityClassification.LIKELY_MANIPULATED and global_ev.available and (global_ev.synthetic_score or 0.0) <= settings.FORENSIC_GLOBAL_AUTHENTIC_THRESHOLD and local_ev.available and local_ev.strength == LocalAnomalyStrength.STRONG_LOCAL_ANOMALY:
            if temporal_ev is not None and temporal_ev.available:
                explanation.append(
                    "The analysis found limited evidence that the entire frame was globally AI-generated, but strong, persistent localized forensic evidence of manipulation was detected in the face/subject region across video frames."
                )
            else:
                forg_str = f"forgery score: {local_ev.forgery_detection_score:.2f}, " if local_ev.forgery_detection_score is not None else ""
                explanation.append(
                    f"Global synthetic evidence is low ({global_ev.synthetic_score * 100:.1f}%), but strong, corroborated localized forensic evidence (peak tampering: {local_ev.peak_local_evidence:.2f}, {forg_str}reliability: {local_ev.reliability}) was detected overlapping the detected subject/face area."
                )

        # 1. Global Evidence Points
        if global_ev.available and global_ev.synthetic_score is not None:
            synth_pct = global_ev.synthetic_score * 100.0
            if global_ev.strength == EvidenceStrength.STRONG:
                explanation.append(f"Global synthetic evidence is strong ({synth_pct:.1f}% synthetic likelihood via UnivFD CLIP ViT-L/14).")
            elif global_ev.strength == EvidenceStrength.NONE:
                explanation.append(f"Global synthetic evidence is low ({synth_pct:.1f}% synthetic likelihood), indicating authentic whole-image visual representations.")
            else:
                explanation.append(f"Global synthetic evidence is indeterminate ({synth_pct:.1f}% synthetic likelihood).")

        # 2. Local Evidence Points
        if local_ev.available:
            if local_ev.strength == LocalAnomalyStrength.STRONG_LOCAL_ANOMALY:
                explanation.append(f"Local forensic analysis (TruFor) detected high-evidence pixel manipulation anomalies (peak score: {local_ev.peak_local_evidence:.2f} across {local_ev.suspicious_region_count} region(s)).")
            elif local_ev.strength == LocalAnomalyStrength.MODERATE_LOCAL_ANOMALY:
                explanation.append(f"Local forensic analysis detected moderate anomaly components ({local_ev.suspicious_region_count} region(s), peak evidence: {local_ev.peak_local_evidence:.2f}).")
            elif local_ev.strength == LocalAnomalyStrength.WEAK_LOCAL_ANOMALY:
                explanation.append("Local forensic analysis detected only minor, isolated noise fluctuations.")
            else:
                explanation.append("No substantial or reliable localized manipulation anomalies were detected.")

        # 3. Temporal Evidence Points (Video)
        if temporal_ev is not None and temporal_ev.available:
            if temporal_ev.persistent_anomaly:
                explanation.append(f"Forensic anomalies persist across consecutive video frames ({temporal_ev.suspicious_frame_percentage:.1f}% of timeline).")
            elif temporal_ev.transient_anomaly:
                explanation.append("Anomalies were isolated to a single frame (transient artifact), which alone is insufficient to substantiate video manipulation.")
            elif temporal_ev.intermittent_anomaly:
                explanation.append(f"Anomalies appear intermittently across non-consecutive frames ({temporal_ev.suspicious_frame_percentage:.1f}% of timeline).")
            else:
                explanation.append(f"Video exhibits stable temporal consistency across sampled frames ({temporal_ev.valid_frame_percentage:.1f}% valid frame sampling).")

        # 4. Subject Overlap Points
        if subject_ev.subject_count > 0:
            if subject_ev.anomaly_overlap_count > 0:
                explanation.append(f"Forensic anomalies overlap {subject_ev.anomaly_overlap_count} detected subject/face area(s).")
            else:
                explanation.append(f"Detected {subject_ev.subject_count} subject(s) with no spatial anomaly overlap.")

        # 5. Agreement & Confidence Context
        if agreement == AgreementState.CONFLICTING:
            explanation.append("Global and localized forensic signals disagree; the assessment has been classified conservatively as INDETERMINATE.")
            warnings.append("Global and localized forensic signals disagree. The result has therefore been classified as indeterminate.")
        elif agreement == AgreementState.STRONG_AGREEMENT:
            explanation.append(f"Multiple independent forensic sources demonstrate strong evidence convergence with {confidence.value} assessment confidence.")
        elif agreement == AgreementState.PARTIAL_AGREEMENT:
            if verdict == AuthenticityClassification.LIKELY_MANIPULATED:
                explanation.append(f"Localized forensic evidence was corroborated against detected subjects, supporting a {verdict.value} assessment with {confidence.value} confidence.")
            else:
                explanation.append(f"Forensic signals partially converge with {confidence.value} assessment confidence.")
        elif agreement == AgreementState.INSUFFICIENT:
            explanation.append("Available evidence is insufficient for a reliable determination.")
            warnings.append("Available forensic evidence is weak or incomplete.")

        if quality_ev.status == QualityStatus.POOR:
            warnings.append("Media quality is limited (low resolution or high compression), which may impair localized noise analysis.")

        return explanation, warnings, limitations

    @classmethod
    def fuse(
        cls,
        media_type: MediaType,
        scannable: bool,
        metadata: MediaMetadata,
        unscannable_reason: Optional[str] = None,
        detections: Optional[List[DetectionItem]] = None,
        faces: Optional[List[FaceItem]] = None,
        forensics: Optional[GlobalForensicResult] = None,
        local_forensics: Optional[LocalForensicResult] = None,
        frequency_forensics: Optional[FrequencyForensicResult] = None,
        temporal_forensics: Optional[TemporalForensicResult] = None,
        tracks: Optional[List[SubjectTrack]] = None,
        artifact_urls: Optional[Dict[str, str]] = None,
        ood_metrics: Optional[Dict[str, Any]] = None,
        manipulated_objects: Optional[List[ManipulatedObjectItem]] = None,
        gend_score: Optional[float] = None,
        npr_score: Optional[float] = None,
        localized_reenactment: bool = False
    ) -> FinalAssessmentReport:
        detections = detections or []
        faces = faces or []
        artifact_urls = artifact_urls or {}
        manipulated_objects = manipulated_objects or []

        # 1. Evaluate Normalized Evidence Summaries
        global_ev = cls.evaluate_global_evidence(forensics)
        local_ev = cls.evaluate_local_evidence(local_forensics)
        frequency_ev = cls.evaluate_frequency_evidence(frequency_forensics)
        temporal_ev = cls.evaluate_temporal_evidence(temporal_forensics)
        associations = local_forensics.subject_associations if local_forensics else None
        subject_ev = cls.evaluate_subject_evidence(detections, faces, tracks, associations)
        quality_ev = cls.evaluate_quality_evidence(metadata, scannable, unscannable_reason, temporal_ev)

        # 2. Phase 42/43: 2-Model Fusion (UniVFD + GenD) with Phase 43 Failure Mode Gates
        # Extract UniVFD score
        univfd_score: Optional[float] = None
        if forensics is not None and forensics.available and forensics.synthetic_probability is not None:
            univfd_score = float(forensics.synthetic_probability)
        elif global_ev is not None and global_ev.synthetic_score is not None:
            univfd_score = float(global_ev.synthetic_score)

        # GenD score passed or from evaluations
        gend_val: Optional[float] = float(gend_score) if gend_score is not None else None

        # Priority 0: GenD Confidence Gate
        # GenD expects centered, tight face crops. On webcam/uncentered photos or missing/low-confidence faces,
        # GenD produces 1.0000 spikes. If face confidence < 0.85 OR face bounding box < 10% of image area,
        # suppress GenD's vote and rely on UniVFD alone. Video media preserves GenD vote.
        is_video = (media_type == MediaType.VIDEO) or (metadata is not None and metadata.media_type == MediaType.VIDEO)
        max_face_conf = 0.0
        max_face_area_ratio = 0.0
        if faces:
            img_area = float(metadata.width * metadata.height) if (metadata and metadata.width and metadata.height) else 0.0
            max_face_conf = float(max(f.confidence for f in faces))
            if img_area > 0:
                max_face_area = max((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) for f in faces)
                max_face_area_ratio = float(max_face_area / img_area)
            else:
                max_face_area_ratio = 0.20

        gend_suppressed = False
        gend_damped = False
        gend_damping_factor = 0.5
        gend_suppressed_by_area = False
        gend_suppression_reason = None
        gend_damped_reason = None
        if gend_val is not None:
            min_face_area = 0.01 if is_video else 0.10
            min_face_conf = 0.60 if is_video else 0.70
            if not faces and not is_video:
                gend_suppressed = True
                gend_suppression_reason = "GenD vote suppressed (no face detected)"
            elif max_face_area_ratio < min_face_area:
                if max_face_conf < min_face_conf:
                    gend_suppressed = True
                    gend_suppressed_by_area = True
                    gend_suppression_reason = f"GenD vote suppressed (non-centered face: {max_face_area_ratio*100:.1f}% < {min_face_area*100:.0f}% area and confidence: {max_face_conf:.2f} < {min_face_conf:.2f})"
                else:
                    # Small face in wide shot with high confidence: keep vote with damping factor 0.5
                    gend_damped = True
                    gend_damped_reason = f"GenD vote retained with 0.5 damping factor (wide shot confident face: {max_face_area_ratio*100:.1f}% area, confidence {max_face_conf:.2f} >= {min_face_conf:.2f})"
            elif not is_video and max_face_conf < 0.85:
                gend_suppressed = True
                gend_suppression_reason = f"GenD vote suppressed (low face confidence: {max_face_conf:.2f} < 0.85)"

        # Priority 1: Social Media Heavy Compression Gate
        # If compression is detected as HEAVY (Q < 80), suppress GenD's vote because compression
        # destroys facial manipulation boundaries and collapses GenD signal to chance.
        qm = metadata.quality_metrics if metadata else None
        est_q = getattr(qm, "estimated_jpeg_quality", None) if qm else None
        comp_tier = getattr(qm, "compression_tier", None) if qm else (quality_ev.compression_tier if quality_ev else None)
        is_heavy_compression = (
            comp_tier == "HEAVY" or
            (est_q is not None and est_q < 80)
        )
        # Priority 1: Social Media Heavy Compression Gate
        npr_active = (
            not is_video
            and is_heavy_compression
            and npr_score is not None
            and getattr(settings, "NPR_ENABLED_FOR_COMPRESSED", True)
        )
        # Priority 1: Soften GenD compression suppression on heavy social media compression
        if not is_video and is_heavy_compression and gend_val is not None:
            q_desc = f"Q={est_q}" if est_q is not None else "tier=HEAVY"
            if gend_val < 0.60:
                gend_suppressed = True
                gend_damped = False
                gend_suppression_reason = f"GenD vote suppressed (low score on heavy compression: {gend_val:.2f} < 0.60, {q_desc})"
            else:
                gend_suppressed = False
                gend_damped = True
                gend_damping_factor = 0.25
                gend_damped_reason = f"GenD vote retained with severe damping (0.25) under heavy compression ({q_desc}, score: {gend_val:.2f} >= 0.60)"

        threshold = float(getattr(settings, "FUSION_SIMPLE_THRESHOLD", 0.45))
        univfd_single_threshold = float(getattr(settings, "FUSION_UNIVFD_THRESHOLD", 0.50))

        # Priority 3 Integration: Fine-tuned fusion head
        finetuned_head_pkg = _get_finetuned_head() if (USE_FINETUNED_HEAD and getattr(settings, "USE_FINETUNED_HEAD", True)) else None
        fused_score = None
        head_used = False

        if finetuned_head_pkg is not None and "model" in finetuned_head_pkg:
            try:
                head_model = finetuned_head_pkg["model"]

                # 1. EfficientNet score (Spatial probability)
                if forensics and forensics.available and forensics.details:
                    feat_eff = float(forensics.details.get("spatial_probability", forensics.synthetic_probability or 0.5))
                elif forensics and forensics.available and forensics.synthetic_probability is not None:
                    feat_eff = float(forensics.synthetic_probability)
                elif global_ev and global_ev.synthetic_score is not None:
                    feat_eff = float(global_ev.synthetic_score)
                else:
                    feat_eff = 0.5

                # 2. Wavelet high frequency energy ratio
                if forensics and forensics.available and forensics.details:
                    feat_wav = float(forensics.details.get("wavelet_metrics", {}).get("energy_ratio", 1.0))
                else:
                    feat_wav = 1.0

                # 3. GenD score (direct raw model score, unaffected by face-absence suppression)
                feat_gend = float(gend_val) if gend_val is not None else 0.0

                # 4. TruFor peak local manipulation score
                if is_video:
                    feat_trufor = float(getattr(local_ev, "forgery_detection_score", 0.0) or 0.0) if (local_ev and local_ev.available) else 0.0
                else:
                    feat_trufor = float(getattr(local_ev, "max_manipulation_score", None) or getattr(local_ev, "peak_local_evidence", None) or getattr(local_ev, "forgery_detection_score", 0.0) or 0.0) if (local_ev and local_ev.available) else 0.0

                # 5. Compression tier code: 0 = PRISTINE, 1 = MILD, 2 = HEAVY
                comp_code = 0 if comp_tier == "PRISTINE" else (2 if comp_tier == "HEAVY" else 1)

                feat_vec = np.array([[feat_eff, feat_wav, feat_gend, feat_trufor, comp_code]])
                logger.info(f"[DEBUG_FEAT_VEC] is_video={is_video}, feat_vec={feat_vec.tolist()}")
                expected_n = getattr(head_model, "n_features_in_", 5)
                if feat_vec.shape[1] < expected_n:
                    feat_vec = np.pad(feat_vec, ((0, 0), (0, expected_n - feat_vec.shape[1])), mode='constant')
                elif feat_vec.shape[1] > expected_n:
                    feat_vec = feat_vec[:, :expected_n]
                fused_score = float(head_model.predict_proba(feat_vec)[0, 1])
                head_thresh = float(getattr(settings, "FUSION_HEAD_THRESHOLD", 0.50))
                video_thresh = float(getattr(settings, "FUSION_HEAD_VIDEO_THRESHOLD", 0.50))
                threshold = video_thresh if is_video else head_thresh
                detector_contributions = {"learned_fusion_head": 1.0}
                head_used = True
                logger.info(f"[EvidenceFusionEngine] Learned head v3 predict_proba: {fused_score:.4f} (threshold={threshold})")
            except Exception as head_err:
                logger.warning(f"[EvidenceFusionEngine] Head inference failed, falling back to simple average: {head_err}")
                fused_score = None

        if not head_used:
            threshold = float(getattr(settings, "FUSION_SIMPLE_THRESHOLD", 0.45))
            univfd_single_threshold = float(getattr(settings, "FUSION_UNIVFD_THRESHOLD", 0.50))

            if gend_suppressed:
                signal_scores = [univfd_score] if univfd_score is not None else []
                # Align UniVFD scale to ensemble threshold so downstream decisions remain uniform
                fused_score = float(univfd_score * (threshold / univfd_single_threshold)) if univfd_score is not None else 0.5
                detector_contributions = {"univfd": 1.0, "gend": 0.0}
            elif gend_damped:
                u_aligned = float(univfd_score * (threshold / univfd_single_threshold)) if univfd_score is not None else 0.5
                damp_factor = gend_damping_factor if 'gend_damping_factor' in locals() else 0.5
                # If both models strongly agree on manipulation, do not artificially dilute detection confidence
                if univfd_score is not None and gend_val is not None and univfd_score >= threshold and gend_val >= threshold:
                    fused_score = float(0.50 * univfd_score + 0.50 * gend_val)
                    detector_contributions = {"univfd": 0.50, "gend": 0.50}
                elif is_heavy_compression and gend_val is not None and gend_val > 0.90:
                    # Screaming fake on compressed media: trust it (damped) to catch compressed AI images
                    fused_score = float(max(0.75 * u_aligned + 0.25 * gend_val, threshold + 0.15))
                    detector_contributions = {"univfd": 0.75, "gend": 0.25}
                else:
                    g_damped_val = float(gend_val * damp_factor) if gend_val is not None else 0.5
                    g_aligned = float(g_damped_val * (threshold / 0.5))
                    fused_score = float(0.75 * u_aligned + 0.25 * g_aligned)
                    detector_contributions = {"univfd": 0.75, "gend": 0.25}
            else:
                signal_scores = []
                if univfd_score is not None:
                    signal_scores.append(univfd_score)
                if gend_val is not None:
                    signal_scores.append(gend_val)
                fused_score = float(np.mean(signal_scores)) if signal_scores else 0.5
                if univfd_score is not None and gend_val is not None:
                    detector_contributions = {"univfd": 0.50, "gend": 0.50}
                elif univfd_score is not None:
                    detector_contributions = {"univfd": 1.0}
                elif gend_val is not None:
                    detector_contributions = {"gend": 1.0}
                else:
                    detector_contributions = {}

        uncertain_threshold = getattr(settings, "FUSION_UNCERTAIN_THRESHOLD", None)
        if uncertain_threshold is not None:
            uncertain_threshold = float(uncertain_threshold)

        # Determine verdict and confidence
        if not quality_ev.scannable:
            verdict = AuthenticityClassification.UNSCANNABLE
            confidence = ConfidenceLevel.NOT_APPLICABLE
        elif uncertain_threshold is not None and uncertain_threshold <= fused_score < threshold:
            verdict = AuthenticityClassification.INDETERMINATE
            confidence = ConfidenceLevel.LOW
        elif fused_score >= threshold:
            verdict = AuthenticityClassification.LIKELY_MANIPULATED
            if fused_score >= 0.70:
                confidence = ConfidenceLevel.HIGH
            elif fused_score >= 0.50:
                confidence = ConfidenceLevel.MEDIUM
            elif fused_score >= 0.30:
                confidence = ConfidenceLevel.LOW
            else:
                confidence = ConfidenceLevel.MEDIUM
        else:
            verdict = AuthenticityClassification.LIKELY_AUTHENTIC
            if fused_score <= 0.10:
                confidence = ConfidenceLevel.HIGH
            elif fused_score < 0.30:
                confidence = ConfidenceLevel.MEDIUM
            else:
                confidence = ConfidenceLevel.LOW

        # Phase 57 Confidence Tier Override:
        # If compression is HEAVY, cap the confidence at MEDIUM (never HIGH).
        if is_heavy_compression and confidence == ConfidenceLevel.HIGH:
            confidence = ConfidenceLevel.MEDIUM
            logger.info("Confidence capped at MEDIUM due to HEAVY compression.")

        # TruFor's output is stored as localization_signal for display but does NOT vote
        localization_signal = local_ev.peak_local_evidence if local_ev.available else None

        # Check TruFor safety condition
        TRUFOR_FORENSIC_THRESHOLD = 0.85
        has_strong_trufor = (
            local_forensics is not None
            and getattr(local_forensics, "available", False)
            and getattr(local_forensics, "max_manipulation_score", None) is not None
            and local_forensics.max_manipulation_score >= TRUFOR_FORENSIC_THRESHOLD
        )

        # Build Explainable Decision Factors
        factors: List[DecisionFactor] = []
        if gend_suppressed and gend_suppression_reason:
            gate_source = "Compression Gate" if "compression" in gend_suppression_reason else "GenD Gate"
            factors.append(DecisionFactor(
                source=gate_source,
                finding=gend_suppression_reason,
                influence="neutral"
            ))

        if univfd_score is not None:
            factors.append(DecisionFactor(
                source="UniVFD",
                finding=f"UniVFD whole-image synthetic likelihood: {univfd_score:.4f}",
                influence="positive" if univfd_score >= (univfd_single_threshold if gend_suppressed else threshold) else "negative"
            ))
        if gend_val is not None:
            if gend_suppressed:
                if gend_val > 0.90 and gend_suppressed_by_area and has_strong_trufor:
                    finding_str = "GenD detected high likelihood of manipulation but was suppressed by area gate. TruFor corroborates this."
                else:
                    finding_str = f"GenD score: {gend_val:.4f} (vote suppressed by confidence gate)"
                factors.append(DecisionFactor(
                    source="GenD",
                    finding=finding_str,
                    influence="neutral"
                ))
            elif gend_damped:
                factors.append(DecisionFactor(
                    source="GenD",
                    finding=f"GenD deepfake detection score: {gend_val:.4f} (damping factor: 0.5 applied for small face in wide shot)",
                    influence="positive" if gend_val >= threshold else "negative"
                ))
            else:
                factors.append(DecisionFactor(
                    source="GenD",
                    finding=f"GenD deepfake detection score: {gend_val:.4f}",
                    influence="positive" if gend_val >= threshold else "negative"
                ))
        if npr_active and npr_score is not None:
            factors.append(DecisionFactor(
                source="NPR (Residual)",
                finding=f"NPR sub-pixel residual likelihood: {npr_score:.4f} (engaged for HEAVY compression analysis)",
                influence="positive" if npr_score >= 0.50 else "negative"
            ))
        if localization_signal is not None:
            factors.append(DecisionFactor(
                source="TruFor (Localization Only)",
                finding=f"TruFor peak localization anomaly: {localization_signal:.4f} (visualization only, no voting power)",
                influence="neutral"
            ))

        # Phase 60 & Phase 63: Multi-Crop Facial Forensics Reenactment Audit Trail with Corroboration Gate
        has_localized_reenactment = False
        u_score = univfd_score if univfd_score is not None else 0.0
        for f in faces:
            mc = getattr(f, "multicrop_scores", None) or (f.attributes.get("multicrop_scores") if hasattr(f, "attributes") else None)
            if mc:
                full_sc = float(mc.get("full", 0.0))
                max_sc = float(mc.get("max", 0.0))
                if (max_sc - full_sc) > 0.20:
                    if full_sc >= 0.30 or u_score >= 0.30:
                        has_localized_reenactment = True
                        setattr(f, "localized_reenactment", True)
                    else:
                        setattr(f, "localized_reenactment", False)
                        logger.info("[multicrop] Sub-crop escalation suppressed: full face and UniVFD both authenticate.")
            elif getattr(f, "localized_reenactment", False):
                if univfd_score is None or u_score >= 0.30:
                    has_localized_reenactment = True
                else:
                    setattr(f, "localized_reenactment", False)
                    logger.info("[multicrop] Sub-crop escalation suppressed: full face and UniVFD both authenticate.")

        if localized_reenactment and (univfd_score is None or u_score >= 0.30 or has_localized_reenactment):
            has_localized_reenactment = True
        elif localized_reenactment and not has_localized_reenactment and (univfd_score is not None and u_score < 0.30):
            logger.info("[multicrop] Sub-crop escalation suppressed: full face and UniVFD both authenticate.")

        if has_localized_reenactment:
            factors.append(DecisionFactor(
                source="Multi-Crop Facial Forensics",
                finding="Localized facial reenactment detected.",
                influence="positive"
            ))

        # Agreement state between the 2 models
        if univfd_score is not None and gend_val is not None and not gend_suppressed:
            u_vote = univfd_score >= threshold
            g_vote = gend_val >= threshold
            agreement = AgreementState.STRONG_AGREEMENT if u_vote == g_vote else AgreementState.CONFLICTING
        else:
            agreement = AgreementState.PARTIAL_AGREEMENT

        explanation = [
            f"Simplified 2-model fusion score: {fused_score:.4f} (Decision threshold: {threshold:.4f}).",
            f"Evaluated models: UniVFD ({univfd_score if univfd_score is not None else 'N/A'}) and GenD ({gend_val if gend_val is not None else 'N/A'}{', damped (0.5)' if gend_damped else (', suppressed' if gend_suppressed else '')}).",
            f"Final assessment classified as {verdict.value} with {confidence.value} confidence."
        ]
        if has_localized_reenactment:
            explanation.append("Localized facial reenactment detected.")
        if gend_suppressed and gend_suppression_reason:
            explanation.append(gend_suppression_reason)
        elif gend_damped and gend_damped_reason:
            explanation.append(gend_damped_reason)
        if is_heavy_compression and "Confidence capped at MEDIUM due to HEAVY compression." not in explanation:
            explanation.append("Confidence capped at MEDIUM due to HEAVY compression.")
        warnings = []
        if gend_val is not None and gend_val > 0.90 and gend_suppressed_by_area:
            if has_strong_trufor:
                warnings.append(
                    "GenD detected high likelihood of manipulation but was suppressed by area gate. TruFor corroborates this."
                )
            else:
                warnings.append(
                    f"GenD detected high likelihood of manipulation ({gend_val:.4f}) but was suppressed by area gate."
                )
        limitations = [
            "Automated forensic analysis provides probabilistic evidence and cannot establish authenticity or manipulation with absolute certainty.",
            "TruFor noise localization is utilized strictly for spatial artifact visualization, not binary voting."
        ]

        # Extract trufor_peak ahead of overrides
        if is_video and local_forensics and getattr(local_forensics, "forgery_detection_score", None) is not None:
            trufor_peak = float(local_forensics.forgery_detection_score)
        else:
            from scipy.ndimage import label
            loc_map = getattr(local_forensics, "localization_map", None) if local_forensics else None
            if loc_map is not None and isinstance(loc_map, np.ndarray):
                high_mask = (loc_map >= 0.85).astype(np.uint8)
                labeled, n_components = label(high_mask)
                max_cluster_size = max((labeled == i).sum() for i in range(1, n_components + 1)) if n_components > 0 else 0
                if max_cluster_size >= 50 and high_mask.any():
                    trufor_peak = float(loc_map[high_mask > 0].mean())
                else:
                    trufor_peak = float(getattr(local_forensics, "forgery_detection_score", 0.0) or 0.0)
            else:
                trufor_peak = float(getattr(local_forensics, "forgery_detection_score", 0.0) or 0.0) if local_forensics else 0.0

        eff_trufor_peak = max(
            trufor_peak,
            float(getattr(local_forensics, "max_manipulation_score", 0.0) or 0.0) if local_forensics else 0.0,
            float(getattr(local_forensics, "peak_local_evidence", 0.0) or 0.0) if local_forensics else 0.0
        )

        high_coverage_objects = [
            obj for obj in (manipulated_objects or [])
            if getattr(obj, "manipulation_coverage", 0.0) > 0.70
        ]

        # Global Authentic Veto:
        # If TruFor is the ONLY detector panicking (isolated high-frequency artifact/compression noise,
        # eff_trufor_peak > 0.80 or high coverage object), while GenD is not firing (not gend_firing),
        # and the global detector does not confirm manipulation (global_score < 0.50, or under MILD/HEAVY
        # compression global_score < 0.85), default to authentic to prevent compression false positives.
        gend_firing = (gend_val is not None and not gend_suppressed and gend_val >= threshold)
        trufor_panicking = (eff_trufor_peak > 0.80 or bool(high_coverage_objects))
        global_score = float(univfd_score) if univfd_score is not None else 0.50

        global_unconfirmed = (
            (global_score < 0.55)
            or (comp_tier in ["MILD", "HEAVY"] and global_score < 0.85)
        )

        global_veto_applied = False
        global_veto_details = None

        # Global Authentic Veto:
        # Case 1: Isolated TruFor panic under unconfirmed global model
        # Case 2: Pristine/webcam media leaning authentic (global_score < 0.55) where TruFor does not
        # confirm manipulation and GenD had an isolated uncentered/wide-shot spike.
        if is_video:
            trufor_veto = trufor_panicking and (not gend_firing) and global_unconfirmed
        else:
            trufor_veto = trufor_panicking and (not gend_firing) and global_unconfirmed and (not head_used or (fused_score is not None and fused_score < threshold))
        webcam_veto = (
            not is_video
            and global_score < 0.55
            and not trufor_panicking
            and not is_heavy_compression
            and (gend_damped or (gend_val is not None and gend_val >= threshold))
        )

        if trufor_veto or webcam_veto:
            global_veto_applied = True
            if trufor_veto:
                global_veto_details = (
                    f"Global Authentic Veto: Global detector ({global_score:.4f}) and GenD (firing={gend_firing}) "
                    f"authenticate media under {comp_tier} compression, vetoing isolated TruFor anomaly ({eff_trufor_peak:.4f})."
                )
            else:
                global_veto_details = (
                    f"Global Authentic Veto: Global detector ({global_score:.4f} < 0.55) authenticates pristine media, "
                    f"vetoing uncentered/wide-shot GenD spike ({gend_val:.4f})."
                )
            logger.info(f"[EvidenceFusionEngine] {global_veto_details}")
            verdict = AuthenticityClassification.LIKELY_AUTHENTIC
            confidence = ConfidenceLevel.HIGH if (global_score < 0.35 and not is_heavy_compression) else ConfidenceLevel.MEDIUM
            # Clamp fused_score and enforce strong agreement so UX avoids borderline 'Mixed Signals'
            fused_score = min(fused_score, 0.35) if fused_score is not None else 0.35
            agreement = AgreementState.STRONG_AGREEMENT

        # Phase 44: Restore localization override (was removed in Phase 42)
        # If any object has manipulation coverage > 0.70, the verdict is LIKELY_MANIPULATED
        # regardless of UniVFD/GenD scores (unless vetoed by Global Authentic Veto).
        localization_override_applied = False
        localization_override_details = None

        if high_coverage_objects and not global_veto_applied:
            top_obj = max(high_coverage_objects, key=lambda o: o.manipulation_coverage)
            cov_pct = top_obj.manipulation_coverage * 100.0
            lbl = getattr(top_obj, "label", "object")
            verdict = AuthenticityClassification.LIKELY_MANIPULATED
            confidence = ConfidenceLevel.HIGH
            fused_score = max(fused_score, 0.75)
            localization_override_applied = True
            localization_override_details = f"Manipulation localized on {lbl} with {cov_pct:.1f}% coverage."
            logger.info(f"[EvidenceFusion] Localization override applied: {lbl} {cov_pct:.1f}%")
            # Insert as the FIRST decision factor so it appears at top of the audit trail
            factors.insert(0, DecisionFactor(
                source="Object Localization (DeCLIP)",
                finding=f"Localization override: {lbl} has {cov_pct:.1f}% manipulation coverage.",
                influence="positive"
            ))
            explanation.insert(0, localization_override_details)
            for i, line in enumerate(explanation):
                if line.startswith("Final assessment classified as"):
                    explanation[i] = f"Final assessment classified as {verdict.value} with {confidence.value} confidence."
        elif high_coverage_objects and global_veto_applied:
            logger.info("[EvidenceFusion] Localization override suppressed by Global Authentic Veto.")
            factors.insert(0, DecisionFactor(
                source="Global Authentic Veto",
                finding=f"Global authentic signal ({global_score:.4f}) vetoes object localization override ({eff_trufor_peak:.4f}).",
                influence="negative"
            ))
            if global_veto_details and global_veto_details not in explanation:
                explanation.insert(0, global_veto_details)
            for i, line in enumerate(explanation):
                if line.startswith("Final assessment classified as"):
                    explanation[i] = f"Final assessment classified as {verdict.value} with {confidence.value} confidence."

        # Forensic First Override: TruFor evidence cannot be ignored (unless vetoed by Global Authentic Veto)
        trufor_safety_override_applied = False
        TRUFOR_FORENSIC_THRESHOLD = 0.85
        TRUFOR_CONFLICT_THRESHOLD = 0.70
        is_trufor_reliable = (
            local_forensics is not None
            and getattr(local_forensics, "available", False)
            and getattr(local_forensics, "reliability_tier", "MEDIUM") != "LOW"
            and getattr(local_forensics, "reliability", "MEDIUM") != "LOW"
        )
        is_forensic_conflict = (
            is_trufor_reliable
            and trufor_peak >= TRUFOR_CONFLICT_THRESHOLD
            and (fused_score < 0.50 or verdict in [AuthenticityClassification.LIKELY_AUTHENTIC, AuthenticityClassification.INDETERMINATE])
        )
        if (
            not global_veto_applied
            and quality_ev.scannable
            and not head_used
            and not localization_override_applied
            and local_forensics is not None
            and getattr(local_forensics, "available", False)
            and is_trufor_reliable
            and (trufor_peak >= TRUFOR_FORENSIC_THRESHOLD or is_forensic_conflict)
            and (fused_score < 0.50 or verdict in [AuthenticityClassification.LIKELY_AUTHENTIC, AuthenticityClassification.INDETERMINATE])
        ):
            # Elevate verdict, do not allow AUTHENTIC or INDETERMINATE
            verdict = AuthenticityClassification.LIKELY_MANIPULATED
            confidence = ConfidenceLevel.HIGH
            trufor_safety_override_applied = True
            override_msg = (
                f"Forensic Override: TruFor detected {trufor_peak*100:.1f}% "
                f"local manipulation evidence. Verdict elevated from AUTHENTIC/INDETERMINATE."
            )
            warnings.append(override_msg)
            factors.insert(0, DecisionFactor(
                source="TruFor Forensic Override",
                finding=f"Strong local anomaly ({trufor_peak:.2f}) contradicts global score. Forensic First override applied.",
                influence="positive"
            ))
            explanation.insert(0, override_msg)
            # Ensure final assessment explanation item matches updated confidence
            for i, line in enumerate(explanation):
                if line.startswith("Final assessment classified as"):
                    explanation[i] = f"Final assessment classified as {verdict.value} with {confidence.value} confidence."
        elif global_veto_applied and (trufor_peak >= TRUFOR_FORENSIC_THRESHOLD or is_forensic_conflict):
            if not any(f.source == "Global Authentic Veto" for f in factors):
                factors.insert(0, DecisionFactor(
                    source="Global Authentic Veto",
                    finding=f"Global authentic signal ({global_score:.4f}) vetoes TruFor forensic override ({eff_trufor_peak:.4f}).",
                    influence="negative"
                ))
            if global_veto_details and global_veto_details not in explanation:
                explanation.insert(0, global_veto_details)
            for i, line in enumerate(explanation):
                if line.startswith("Final assessment classified as"):
                    explanation[i] = f"Final assessment classified as {verdict.value} with {confidence.value} confidence."

        # Priority 1: Trust screaming GenD (>0.90) on compressed media when global model is blind
        if is_heavy_compression and gend_val is not None and gend_val > 0.90 and not global_veto_applied:
            verdict = AuthenticityClassification.LIKELY_MANIPULATED
            confidence = ConfidenceLevel.MEDIUM
            fused_score = max(fused_score, 0.65) if fused_score is not None else 0.65
            agreement = AgreementState.STRONG_AGREEMENT
            override_msg = f"GenD Trust Override: GenD strongly detects manipulation ({gend_val:.4f} > 0.90) under {comp_tier} compression. Trusted (damped)."
            warnings.append(override_msg)
            factors.insert(0, DecisionFactor(
                source="GenD (Compressed Deepfake Trust)",
                finding=override_msg,
                influence="positive"
            ))
            explanation.insert(0, override_msg)
            for i, line in enumerate(explanation):
                if line.startswith("Final assessment classified as"):
                    explanation[i] = f"Final assessment classified as {verdict.value} with {confidence.value} confidence."

        # Phase 57: Final cap for HEAVY compression (prevents override elevations to HIGH)
        if is_heavy_compression and confidence == ConfidenceLevel.HIGH:
            confidence = ConfidenceLevel.MEDIUM
            logger.info("Confidence capped at MEDIUM due to HEAVY compression.")
            if "Confidence capped at MEDIUM due to HEAVY compression." not in explanation:
                explanation.append("Confidence capped at MEDIUM due to HEAVY compression.")
            for i, line in enumerate(explanation):
                if line.startswith("Final assessment classified as"):
                    explanation[i] = f"Final assessment classified as {verdict.value} with {confidence.value} confidence."

        # Phase 64: OOD Escalation — if we cannot classify, say so honestly
        # Real photos have D_M < 48. Non-face AI (and unseen generators) trigger D_M > 48.
        ood_escalation_applied = False
        ood_escalation_reason = None
        if (
            not is_video
            and ood_metrics is not None 
            and ood_metrics.get("is_ood") 
            and univfd_score is not None
            and univfd_score >= 0.15  # weak signal (not pure noise)
            and univfd_score < 0.50   # not a strong fake signal (already caught by fusion)
        ):
            # Do NOT allow LIKELY_AUTHENTIC on OOD input
            if verdict == AuthenticityClassification.LIKELY_AUTHENTIC:
                verdict = AuthenticityClassification.UNKNOWN_SYNTHESIS
                confidence = ConfidenceLevel.LOW
                ood_escalation_applied = True
                ood_dist_val = float(ood_metrics.get("mahalanobis_distance", ood_metrics.get("distance", 0.0)) or 0.0)
                ood_escalation_reason = (
                    f"Input is out-of-distribution (Mahalanobis distance "
                    f"{ood_dist_val:.1f} > threshold). "
                    "UniVFD shows weak synthetic signal. Cannot reliably classify."
                )
                warnings.append(ood_escalation_reason)
                factors.insert(0, DecisionFactor(
                    source="OOD Escalation",
                    finding=f"OOD detected + weak UniVFD signal ({univfd_score:.2f}). "
                            "Downgraded to UNKNOWN_SYNTHESIS.",
                    influence="neutral"
                ))
                for i, line in enumerate(explanation):
                    if line.startswith("Final assessment classified as"):
                        explanation[i] = f"Final assessment classified as {verdict.value} with {confidence.value} confidence."

        return FinalAssessmentReport(
            final_assessment=verdict,
            confidence_level=confidence,
            agreement_state=agreement,
            decision_factors=factors,
            explanation=explanation,
            global_evidence=global_ev,
            local_evidence=local_ev,
            frequency_evidence=frequency_ev,
            temporal_evidence=temporal_ev,
            subject_evidence=subject_ev,
            quality=quality_ev,
            warnings=warnings,
            limitations=limitations,
            artifact_urls=artifact_urls,
            meta_fusion_version=None,
            meta_fusion_confidence=round(fused_score, 4),
            top_3_feature_contributions=[
                {"feature": "univfd_score", "importance": detector_contributions.get("univfd", 0.5), "value": univfd_score},
                {"feature": "gend_score", "importance": detector_contributions.get("gend", 0.0 if gend_suppressed else 0.5), "value": gend_val}
            ] + ([{"feature": "npr_score", "importance": detector_contributions.get("npr", 0.3), "value": npr_score}] if (npr_active and npr_score is not None) else []),
            detector_contributions=detector_contributions,
            ood_status="unknown_synthesis" if (ood_escalation_applied or verdict == AuthenticityClassification.UNKNOWN_SYNTHESIS) else "normal",
            ood_distance=float(ood_metrics.get("mahalanobis_distance", ood_metrics.get("distance"))) if (ood_metrics and (ood_metrics.get("mahalanobis_distance") is not None or ood_metrics.get("distance") is not None)) else None,
            ood_threshold=float(ood_metrics.get("threshold")) if (ood_metrics and ood_metrics.get("threshold") is not None) else None,
            ood_trigger=bool(ood_metrics.get("is_ood", False)) if ood_metrics else False,
            ood_override_applied=ood_escalation_applied,
            ood_override_reason=ood_escalation_reason,
            localization_override_applied=localization_override_applied,
            localization_override_details=localization_override_details,
            trufor_safety_override_applied=trufor_safety_override_applied,
            global_authentic_veto_applied=global_veto_applied,
            global_authentic_veto_details=global_veto_details,
            manipulated_objects=manipulated_objects
        )


