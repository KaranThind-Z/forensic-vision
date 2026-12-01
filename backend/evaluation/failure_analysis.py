from typing import Dict, List, Tuple
from evaluation.benchmark_schema import (
    EvaluationRawRecord,
    FailureCaseRecord,
    FailureMechanism,
)


def classify_failure_mechanism(
    record: EvaluationRawRecord,
    failure_type: str,
) -> Tuple[FailureMechanism, str]:
    """
    Applies strict, evidence-based rules to classify the probable failure mechanism
    for false positives and false negatives without fabricating attribution.
    """
    gt = record.ground_truth.upper()
    pred = (record.final_verdict or "UNKNOWN").upper()
    manip_type = (record.manipulation_type or "none").lower()

    # 1. FALSE POSITIVES (Ground Truth is AUTHENTIC, but model predicted MANIPULATED or AI_GENERATED)
    if failure_type == "FALSE_POSITIVE":
        if record.trufor_peak_local_evidence is not None and record.trufor_peak_local_evidence >= 0.70:
            if record.univfd_synthetic_probability is not None and record.univfd_synthetic_probability <= 0.35:
                return (
                    FailureMechanism.MECH_EDGE_TEXTURE_FALSE_ALARM,
                    "High TruFor localized peak anomaly on authentic media against low global synthetic baseline.",
                )
        return (
            FailureMechanism.MECH_UNKNOWN,
            "False positive without clear single-module root cause attribution.",
        )

    # 2. FALSE NEGATIVES (Ground Truth is MANIPULATED / AI_GENERATED, but predicted AUTHENTIC or INDETERMINATE)
    if failure_type in ["FALSE_NEGATIVE", "UNEXPECTED_INDETERMINATE"]:
        # Case A: Missed face-swap because face was not detected
        if manip_type == "face_swap" and record.subject_face_count == 0:
            return (
                FailureMechanism.MECH_FACE_DETECTION_MISS,
                "Face detection module failed to register face bounding box for spatial overlap corroboration.",
            )

        # Case B: Heavy compression attenuation
        if record.quality_status in ["POOR", "LIMITED"] or (
            record.compression_quality is not None and any(q in record.compression_quality.lower() for q in ["c40", "q20", "q35"])
        ):
            return (
                FailureMechanism.MECH_COMPRESSION_ATTENUATION,
                "Heavy compression or low visual quality attenuated camera sensor noise residuals.",
            )

        # Case C: Global embedding dilution on localized patch
        if manip_type in ["face_swap", "splicing"] and (
            record.univfd_synthetic_probability is not None and record.univfd_synthetic_probability <= 0.35
        ):
            if record.trufor_peak_local_evidence is not None and record.trufor_peak_local_evidence < 0.65:
                return (
                    FailureMechanism.MECH_GLOBAL_EMBEDDING_DILUTION,
                    "Localized manipulation occupied minor pixel fraction and was not captured by whole-image or local detectors.",
                )

        # Case D: Video transient glitch
        if record.media_type == "video" and record.video_anomaly_behavior == "TRANSIENT":
            return (
                FailureMechanism.MECH_TRANSIENT_GLITCH,
                "Manipulation anomaly was isolated to a single frame and did not meet video persistence thresholds.",
            )

        return (
            FailureMechanism.MECH_UNKNOWN,
            "False negative without clear single-module root cause attribution.",
        )

    return FailureMechanism.MECH_UNKNOWN, "Unclassified failure state."


def extract_failure_cases(records: List[EvaluationRawRecord]) -> List[FailureCaseRecord]:
    """
    Extracts and categorizes all False Positives, False Negatives, and unexpected Indeterminates
    from a set of evaluation records.
    """
    failures: List[FailureCaseRecord] = []

    for r in records:
        if r.status == "ERROR":
            continue

        gt = r.ground_truth.upper()
        pred = (r.final_verdict or "UNKNOWN").upper()

        if gt == "AUTHENTIC":
            if pred in ["MANIPULATED", "LIKELY_MANIPULATED", "AI_GENERATED", "LIKELY_AI_GENERATED"]:
                mech, notes = classify_failure_mechanism(r, "FALSE_POSITIVE")
                failures.append(
                    FailureCaseRecord(
                        sample_id=r.sample_id,
                        ground_truth=gt,
                        final_verdict=pred,
                        failure_type="FALSE_POSITIVE",
                        failure_mechanism=mech,
                        mechanism_notes=notes,
                        univfd_synthetic_prob=r.univfd_synthetic_probability,
                        trufor_forgery_score=r.trufor_forgery_detection_score,
                        trufor_peak_evidence=r.trufor_peak_local_evidence,
                        trufor_reliability=r.trufor_reliability_tier,
                        subject_overlap_pct=r.subject_max_anomaly_overlap_pct,
                        video_persistence=r.video_persistent_anomaly,
                        fusion_rule_triggered=r.fusion_rule_triggered,
                        quality_status=r.quality_status,
                        resolution=r.resolution,
                    )
                )
        elif gt in ["MANIPULATED", "AI_GENERATED"]:
            if pred in ["AUTHENTIC", "LIKELY_AUTHENTIC"]:
                mech, notes = classify_failure_mechanism(r, "FALSE_NEGATIVE")
                failures.append(
                    FailureCaseRecord(
                        sample_id=r.sample_id,
                        ground_truth=gt,
                        final_verdict=pred,
                        failure_type="FALSE_NEGATIVE",
                        failure_mechanism=mech,
                        mechanism_notes=notes,
                        univfd_synthetic_prob=r.univfd_synthetic_probability,
                        trufor_forgery_score=r.trufor_forgery_detection_score,
                        trufor_peak_evidence=r.trufor_peak_local_evidence,
                        trufor_reliability=r.trufor_reliability_tier,
                        subject_overlap_pct=r.subject_max_anomaly_overlap_pct,
                        video_persistence=r.video_persistent_anomaly,
                        fusion_rule_triggered=r.fusion_rule_triggered,
                        quality_status=r.quality_status,
                        resolution=r.resolution,
                    )
                )
            elif pred in ["INDETERMINATE", "UNSCANNABLE"]:
                mech, notes = classify_failure_mechanism(r, "UNEXPECTED_INDETERMINATE")
                failures.append(
                    FailureCaseRecord(
                        sample_id=r.sample_id,
                        ground_truth=gt,
                        final_verdict=pred,
                        failure_type="UNEXPECTED_INDETERMINATE",
                        failure_mechanism=mech,
                        mechanism_notes=notes,
                        univfd_synthetic_prob=r.univfd_synthetic_probability,
                        trufor_forgery_score=r.trufor_forgery_detection_score,
                        trufor_peak_evidence=r.trufor_peak_local_evidence,
                        trufor_reliability=r.trufor_reliability_tier,
                        subject_overlap_pct=r.subject_max_anomaly_overlap_pct,
                        video_persistence=r.video_persistent_anomaly,
                        fusion_rule_triggered=r.fusion_rule_triggered,
                        quality_status=r.quality_status,
                        resolution=r.resolution,
                    )
                )

    return failures


def summarize_failure_mechanisms(failures: List[FailureCaseRecord]) -> Dict[str, int]:
    """Computes distribution count across failure mechanism taxonomy."""
    summary: Dict[str, int] = {}
    for f in failures:
        k = f.failure_mechanism.value if hasattr(f.failure_mechanism, "value") else str(f.failure_mechanism)
        summary[k] = summary.get(k, 0) + 1
    return summary
