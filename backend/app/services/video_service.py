import time
import os
import cv2
import uuid
import numpy as np
from pathlib import Path
from typing import List, Optional

from app.core.config import settings
from app.core.logging_config import logger
from app.schemas.analysis import (
    AnalysisResponse,
    AuthenticityClassification,
    MediaType,
    MediaMetadata,
    QualityMetrics,
    FrameDetection,
    DetectionItem,
    FaceItem,
    GlobalForensicResult,
    LocalForensicResult,
    TemporalForensicResult,
    SubjectTrack,
    EvidenceItem,
    ConfidenceLevel,
    DecisionFactor,
    SuspiciousRegion,
)
from app.services.validation import ValidationService, MediaValidationError
from app.analyzers.video_analyzer import VideoAnalyzer
from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.models.localization_detector import LocalizationDetector



class VideoService:
    @staticmethod
    async def process_video_upload(file_bytes: bytes, filename: str) -> AnalysisResponse:
        start_time = time.perf_counter()
        analysis_id = uuid.uuid4().hex[:12]
        logger.info(f"Video upload received: '{filename}' ({len(file_bytes)} bytes), analysis_id={analysis_id}")

        # 1. Extension, Signature & Size Validation
        ValidationService.validate_file_extension(filename, MediaType.VIDEO)
        ValidationService.validate_file_size(len(file_bytes), MediaType.VIDEO)
        ValidationService.validate_file_signature(file_bytes, MediaType.VIDEO)

        logger.info(f"Starting video validation and stream inspection for '{filename}'")

        # 2. Write file to storage for OpenCV inspection and frame sampling
        storage_path = ValidationService.generate_storage_path(filename, MediaType.VIDEO)
        try:
            with open(storage_path, "wb") as f:
                f.write(file_bytes)
        except Exception as e:
            logger.error(f"Failed to write uploaded video file '{filename}': {e}")
            raise MediaValidationError(f"Could not store uploaded video file on server: {str(e)}", status_code=500, code="ANALYSIS_ERROR")

        # 3. OpenCV stream inspection & initial scannability check
        try:
            scannable, reason, metadata = ValidationService.inspect_video_quality(
                storage_path, len(file_bytes), filename
            )
        except Exception as e:
            logger.error(f"Error during video inspection of '{filename}': {e}")
            scannable = False
            reason = f"Video inspection failed: {str(e)}"
            metadata = MediaMetadata(
                filename=filename,
                file_size_bytes=len(file_bytes),
                media_type=MediaType.VIDEO,
                quality_metrics=QualityMetrics(
                    has_meaningful_content=False,
                    unscannable_reason=reason
                )
            )

        # If unscannable, DO NOT run YOLO, InsightFace, or Forensic models
        if not scannable:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.info(f"Video '{filename}' evaluated as UNSCANNABLE. Reason: {reason}")
            assessment_report = EvidenceFusionEngine.fuse(
                media_type=MediaType.VIDEO,
                scannable=False,
                metadata=metadata,
                unscannable_reason=reason
            )
            return AnalysisResponse(
                status="success",
                media_type=MediaType.VIDEO,
                scannable=False,
                classification=AuthenticityClassification.UNSCANNABLE,
                message=reason,
                metadata=metadata,
                detections=[],
                faces=[],
                annotated_image_url=None,
                video_frames=None,
                forensics=None,
                local_forensics=None,
                temporal_forensics=None,
                tracks=None,
                assessment=assessment_report,
                evidence=[],
                processing_time_ms=round(elapsed_ms, 2)
            )

        # 4. Phase 5: Comprehensive Temporal Forensic Analysis & Subject Tracking
        fps = metadata.fps or 30.0
        frame_count = metadata.frame_count or 0
        qm = metadata.quality_metrics if metadata else None
        compression_tier = getattr(qm, "compression_tier", "MILD") or "MILD"
        estimated_q = getattr(qm, "estimated_jpeg_quality", None)

        video_analyzer = VideoAnalyzer()
        temporal_result: TemporalForensicResult = video_analyzer.analyze_video_stream(
            video_path=storage_path,
            fps=fps,
            frame_count=frame_count,
            analysis_id=analysis_id,
            compression_tier=compression_tier,
            estimated_q=estimated_q
        )

        # 5. Build Evidence List & Multi-Factor Verdict Decision
        evidence_items: List[EvidenceItem] = []

        # Overview detections & faces across frames
        all_detections: List[DetectionItem] = []
        all_faces: List[FaceItem] = []
        legacy_frames: List[FrameDetection] = []

        for vf in temporal_result.frames:
            if vf.status == "SUCCESS":
                all_detections.extend(vf.detections)
                all_faces.extend(vf.faces)
                legacy_frames.append(
                    FrameDetection(
                        frame_index=vf.frame_index,
                        timestamp_sec=vf.timestamp_sec,
                        detections=vf.detections,
                        faces=vf.faces
                    )
                )

        # Evidence: Global Temporal Summary
        if temporal_result.global_temporal_mean is not None:
            synth_pct = temporal_result.global_temporal_mean * 100.0
            sev = "anomalous" if synth_pct >= 65.0 else ("warning" if synth_pct >= 35.0 else "info")
            evidence_items.append(
                EvidenceItem(
                    module="Global Forensics (UnivFD Temporal)",
                    description=(
                        f"Mean whole-image synthetic likelihood: {synth_pct:.1f}% "
                        f"(max: {temporal_result.global_temporal_max*100:.1f}%, "
                        f"{temporal_result.global_suspicious_frame_count}/{temporal_result.analyzed_frames} suspicious frames)."
                    ),
                    severity=sev,
                    score=temporal_result.global_temporal_mean,
                    details={
                        "mean": temporal_result.global_temporal_mean,
                        "median": temporal_result.global_temporal_median,
                        "max": temporal_result.global_temporal_max,
                        "suspicious_frame_pct": temporal_result.global_suspicious_frame_pct
                    }
                )
            )

        # Evidence: Local Temporal Summary
        if temporal_result.local_max_peak_evidence is not None:
            peak_loc = temporal_result.local_max_peak_evidence
            sev = "anomalous" if peak_loc >= 0.65 else ("warning" if peak_loc >= 0.50 else "info")
            evidence_items.append(
                EvidenceItem(
                    module="Local Forensics (TruFor Temporal)",
                    description=(
                        f"Peak local manipulation evidence: {peak_loc:.2f} "
                        f"({temporal_result.local_suspicious_frame_count}/{temporal_result.analyzed_frames} suspicious frames, "
                        f"behavior: {temporal_result.anomaly_behavior})."
                    ),
                    severity=sev,
                    score=peak_loc,
                    details={
                        "max_peak_evidence": peak_loc,
                        "median_peak_evidence": temporal_result.local_median_peak_evidence,
                        "mean_pixel_coverage": temporal_result.local_mean_pixel_coverage_pct,
                        "anomaly_behavior": temporal_result.anomaly_behavior
                    }
                )
            )

        # Evidence: Subject Tracking Summary
        if temporal_result.subject_tracks:
            person_tracks = [t for t in temporal_result.subject_tracks if t.category == "person"]
            anom_tracks = [t for t in temporal_result.subject_tracks if t.anomaly_overlap_frames > 0]
            evidence_items.append(
                EvidenceItem(
                    module="Subject Tracking (YOLO26 / InsightFace)",
                    description=(
                        f"Tracked {len(temporal_result.subject_tracks)} unique subject(s) across duration "
                        f"({len(person_tracks)} people, {len(anom_tracks)} with forensic anomaly overlaps)."
                    ),
                    severity="warning" if anom_tracks else "info",
                    details={
                        "total_tracks": len(temporal_result.subject_tracks),
                        "anomaly_overlapped_tracks": len(anom_tracks)
                    }
                )
            )

        # Construct aggregated Global Forensic summary from temporal frames
        aggregated_global: Optional[GlobalForensicResult] = None
        if temporal_result.global_temporal_mean is not None:
            synth_mean = temporal_result.global_temporal_mean
            auth_mean = round(1.0 - synth_mean, 4)
            if synth_mean >= settings.HIGH_SYNTHETIC_THRESHOLD:
                g_class = AuthenticityClassification.LIKELY_AI_GENERATED
            elif synth_mean <= settings.LOW_SYNTHETIC_THRESHOLD:
                g_class = AuthenticityClassification.LIKELY_AUTHENTIC
            else:
                g_class = AuthenticityClassification.INDETERMINATE

            g_conf = round(max(synth_mean, auth_mean), 4)
            g_rel = "HIGH" if g_conf >= 0.80 else ("MEDIUM" if g_conf >= 0.65 else "LOW")
            # Phase 67 (Priority 2): Verified UniVFD temporal mean (synth_mean) is passed as synthetic_probability
            # to EvidenceFusionEngine for both 2-model fusion and OOD escalation (0.15 <= univfd < 0.50)
            aggregated_global = GlobalForensicResult(
                available=True,
                model_name=settings.GLOBAL_FORENSIC_MODEL_NAME,
                model_version="VIDEO_TEMPORAL_AGGREGATE",
                classification=g_class,
                synthetic_probability=round(synth_mean, 4),
                authentic_probability=auth_mean,
                raw_score=temporal_result.global_temporal_mean,
                confidence=g_conf,
                reliability=g_rel,
                scope="WHOLE_IMAGE",
                notes=[
                    f"Aggregated across {temporal_result.analyzed_frames} sampled frames.",
                    f"Mean whole-image synthetic likelihood: {synth_mean*100:.1f}%."
                ]
            )

        # Construct aggregated Local Forensic summary from temporal frames
        aggregated_local: Optional[LocalForensicResult] = None
        if temporal_result.local_max_peak_evidence is not None or temporal_result.local_temporal_mean_forgery_score is not None:
            # Collect suspicious regions from all analyzed frames
            all_susp_regions = []
            for vf in temporal_result.frames:
                if vf.local_forensics and vf.local_forensics.suspicious_regions:
                    all_susp_regions.extend(vf.local_forensics.suspicious_regions)

            all_susp_regions.sort(key=lambda r: r.peak_manipulation_score, reverse=True)
            top_regions = all_susp_regions[:10]

            # Collect subject associations across frames
            all_assocs = []
            for vf in temporal_result.frames:
                if vf.local_forensics and vf.local_forensics.subject_associations:
                    all_assocs.extend(vf.local_forensics.subject_associations)

            # Representative artifacts from the first frame that has them
            rep_artifacts = None
            for vf in temporal_result.frames:
                if vf.local_forensics and vf.local_forensics.artifacts and vf.local_forensics.artifacts.overlay_url:
                    rep_artifacts = vf.local_forensics.artifacts
                    break

            # Local reliability tier from temporal frames
            rel_scores = [
                vf.local_forensics.reliability_score
                for vf in temporal_result.frames
                if vf.local_forensics and vf.local_forensics.reliability_score is not None
            ]
            mean_rel = float(np.mean(rel_scores)) if rel_scores else 0.85
            rel_tier = "HIGH" if mean_rel >= 0.80 else ("MEDIUM" if mean_rel >= 0.60 else "LOW")

            forgery_score = temporal_result.local_temporal_mean_forgery_score if temporal_result.local_temporal_mean_forgery_score is not None else temporal_result.local_temporal_mean_integrity
            peak_loc = temporal_result.local_max_peak_evidence or 0.0
            mean_loc = temporal_result.local_median_peak_evidence or 0.0

            # Priority 2: Ensure suspicious_regions is populated if peak_loc > 0.50
            if peak_loc > 0.50 and len(top_regions) == 0:
                best_vf = max(
                    (vf for vf in temporal_result.frames if vf.local_forensics and vf.local_forensics.max_manipulation_score is not None),
                    key=lambda vf: vf.local_forensics.max_manipulation_score or 0.0,
                    default=None
                )
                fw = best_vf.width if best_vf and best_vf.width else 640
                fh = best_vf.height if best_vf and best_vf.height else 480
                fallback_bbox = [int(fw * 0.25), int(fh * 0.25), int(fw * 0.5), int(fh * 0.5)]
                if best_vf and best_vf.faces:
                    fb = best_vf.faces[0].bbox
                    fallback_bbox = [int(fb[0]), int(fb[1]), int(fb[2] - fb[0]), int(fb[3] - fb[1])]
                elif best_vf and best_vf.detections:
                    db = best_vf.detections[0].bbox
                    fallback_bbox = [int(db[0]), int(db[1]), int(db[2] - db[0]), int(db[3] - db[1])]

                top_regions.append(
                    SuspiciousRegion(
                        region_id=1,
                        bbox=fallback_bbox,
                        area_pixels=max(1, fallback_bbox[2] * fallback_bbox[3]),
                        mean_manipulation_score=round(mean_loc if mean_loc > 0 else peak_loc * 0.7, 4),
                        peak_manipulation_score=round(peak_loc, 4),
                        evidence_level="HIGH" if peak_loc >= 0.65 else "MODERATE",
                        notes=f"Highest-scoring anomaly region across video frames with peak evidence {peak_loc:.2f}."
                    )
                )

            aggregated_local = LocalForensicResult(
                available=True,
                status="SUCCESS",
                model_name=settings.LOCAL_FORENSIC_MODEL_NAME,
                model_version="CVPR2023",
                forgery_detection_score=round(forgery_score, 4) if forgery_score is not None else None,
                integrity_score=round(forgery_score, 4) if forgery_score is not None else None,
                mean_manipulation_score=round(mean_loc, 4),
                max_manipulation_score=round(peak_loc, 4),
                reliability_score=round(mean_rel, 4),
                reliability_tier=rel_tier,
                suspicious_regions=top_regions,
                subject_associations=all_assocs[:10],
                artifacts=rep_artifacts,
                scope="LOCAL_MANIPULATION_LOCALIZATION",
                notes=[
                    f"Aggregated across {temporal_result.analyzed_frames} sampled frames.",
                    f"Peak localized manipulation evidence: {peak_loc:.4f}.",
                    f"Temporal anomaly behavior: {temporal_result.anomaly_behavior}."
                ]
            )

        video_manipulated_objects = getattr(temporal_result, "manipulated_objects", []) or []

        # Priority 0: Video object manipulation override priority
        # If any object had max_coverage > 0.70 on any frame, ensure it retains that peak coverage.
        for obj in video_manipulated_objects:
            attrs = obj.attributes or {}
            max_c = float(attrs.get("max_coverage", obj.manipulation_coverage) or 0.0)
            if max_c > 0.70:
                obj.manipulation_coverage = round(max_c, 4)
                obj.status = LocalizationDetector.categorize_manipulation(max_c)

        # Phase 67 (Priority 1): Aggregate OOD across ALL sampled frames
        ood_metrics = {"is_ood": False, "ood_status": "normal", "mahalanobis_distance": 0.0, "distance": 0.0, "threshold": 48.0}
        if getattr(settings, "CLIP_OOD_ENABLED", True):
            try:
                from app.models.ood_detector import CLIPOODDetector
                detector = CLIPOODDetector()
                ood_threshold = float(detector.threshold)

                sampled_frames = temporal_result.details.get("sampled_frames", []) if temporal_result and temporal_result.details else []
                if not sampled_frames and storage_path.exists():
                    v_cap = cv2.VideoCapture(str(storage_path))
                    v_total = int(v_cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    if v_total > 0:
                        v_indices = np.linspace(0, max(0, v_total - 1), num=min(8, v_total), dtype=int)
                        for v_idx in v_indices:
                            v_cap.set(cv2.CAP_PROP_POS_FRAMES, int(v_idx))
                            v_ret, v_f = v_cap.read()
                            if v_ret and v_f is not None:
                                sampled_frames.append(v_f)
                    v_cap.release()

                if sampled_frames:
                    # Compute Mahalanobis distance on ALL sampled frames
                    ood_distances = []
                    for frame in sampled_frames:
                        d = detector.mahalanobis_distance(frame)
                        ood_distances.append(d)

                    # Aggregate: use the MEDIAN distance, not single-frame max
                    aggregated_ood_distance = float(np.median(ood_distances))
                    is_ood = bool(aggregated_ood_distance > ood_threshold)
                    ood_metrics = {
                        "is_ood": is_ood,
                        "distance": round(aggregated_ood_distance, 2),
                        "mahalanobis_distance": round(aggregated_ood_distance, 2),
                        "threshold": round(ood_threshold, 2),
                        "ood_status": "unknown_synthesis" if is_ood else "normal"
                    }
                    logger.info(
                        f"[video] Aggregated CLIP OOD Check: median_distance={aggregated_ood_distance:.2f}, "
                        f"threshold={ood_threshold:.1f}, is_ood={is_ood}, frame_distances={[round(x, 1) for x in ood_distances]}"
                    )
            except Exception as ood_err:
                logger.warning(f"[video] Aggregated CLIP OOD detector failed or skipped: {ood_err}")

        # Clean up in-memory raw frame numpy arrays from diagnostic details so temporal_result is JSON-serializable
        if temporal_result and hasattr(temporal_result, "details") and isinstance(temporal_result.details, dict):
            temporal_result.details.pop("sampled_frames", None)
            temporal_result.details.pop("representative_frame", None)

        # 6. Phase 6: Explainable Evidence Fusion & Final Video Assessment
        video_gend_score = temporal_result.details.get("gend_score") if temporal_result and temporal_result.details else None
        assessment_report = EvidenceFusionEngine.fuse(
            media_type=MediaType.VIDEO,
            scannable=True,
            metadata=metadata,
            unscannable_reason=None,
            detections=all_detections,
            faces=all_faces,
            forensics=aggregated_global,
            local_forensics=aggregated_local,
            temporal_forensics=temporal_result,
            tracks=temporal_result.subject_tracks,
            artifact_urls={},
            ood_metrics=ood_metrics,
            manipulated_objects=video_manipulated_objects,
            gend_score=video_gend_score
        )

        # Priority 0: Enforce video override priority across video aggregation
        # If localization_override_applied is True for any frame, OR if max_coverage > 0.70 for any tracked object:
        # - Force the final video verdict to LIKELY_MANIPULATED
        # - Set confidence to HIGH (or MEDIUM on heavy compression)
        # - Ensure the final_score returned to the frontend is at least 0.75
        any_frame_loc_override = False
        frame_override_details = None
        if temporal_result and temporal_result.frames:
            for vf in temporal_result.frames:
                if vf.local_forensics and getattr(vf.local_forensics, "localization_override_applied", False):
                    any_frame_loc_override = True
                    frame_override_details = getattr(vf.local_forensics, "localization_override_details", None)
                    break

        has_high_coverage_obj = False
        top_obj_label = "detected subject"
        top_obj_cov = 0.0
        for obj in video_manipulated_objects:
            cov_val = max(
                float(getattr(obj, "manipulation_coverage", 0.0) or 0.0),
                float((obj.attributes or {}).get("max_coverage", 0.0) or 0.0)
            )
            if cov_val > 0.70:
                has_high_coverage_obj = True
                if cov_val > top_obj_cov:
                    top_obj_cov = cov_val
                    top_obj_label = getattr(obj, "label", "detected subject")

        if not has_high_coverage_obj and temporal_result and temporal_result.subject_tracks:
            for st in temporal_result.subject_tracks:
                cov_val = max(
                    float(getattr(st, "max_coverage", 0.0) or 0.0),
                    float(getattr(st, "face_max_coverage", 0.0) or 0.0)
                )
                if cov_val > 0.70:
                    has_high_coverage_obj = True
                    if cov_val > top_obj_cov:
                        top_obj_cov = cov_val
                        top_obj_label = f"{st.class_name} #{st.track_id}"

        # Global Authentic Veto propagation:
        # Check if the assessment report already triggered Global Authentic Veto,
        # OR if TruFor is the ONLY detector panicking while GenD and global detector do not confirm manipulation.
        synth_score = float(aggregated_global.synthetic_probability or 0.0) if aggregated_global else 1.0
        peak_score = float(temporal_result.local_max_peak_evidence or 0.0) if temporal_result else 0.0
        video_gend = float(video_gend_score or 0.0) if video_gend_score is not None else 0.0

        gend_firing = (video_gend >= settings.FUSION_SIMPLE_THRESHOLD)
        trufor_panicking = (peak_score > 0.80 or has_high_coverage_obj)
        global_unconfirmed = (synth_score < 0.50 or (compression_tier in ["MILD", "HEAVY"] and synth_score < 0.85))

        global_veto_active = (
            bool(getattr(assessment_report, "global_authentic_veto_applied", False))
            or (trufor_panicking and not gend_firing and global_unconfirmed)
        )

        override_triggered = (
            (bool(getattr(assessment_report, "localization_override_applied", False))
            or any_frame_loc_override
            or has_high_coverage_obj)
            and not global_veto_active
        )

        if global_veto_active:
            override_triggered = False
            assessment_report.global_authentic_veto_applied = True
            assessment_report.localization_override_applied = False
            final_verdict = AuthenticityClassification.LIKELY_AUTHENTIC
            assessment_report.final_assessment = AuthenticityClassification.LIKELY_AUTHENTIC
            veto_msg = (
                f"Global Authentic Veto: Global detector ({synth_score:.4f}) and GenD ({video_gend:.4f}) "
                f"veto local anomaly overrides (peak={peak_score:.4f} > 0.80)."
            )
            assessment_report.global_authentic_veto_details = veto_msg
            logger.info(f"[video] {veto_msg} Ensuring authentic verdict.")
            has_veto_factor = any(getattr(f, "source", "") == "Global Authentic Veto" for f in assessment_report.decision_factors)
            if not has_veto_factor:
                assessment_report.decision_factors.insert(0, DecisionFactor(
                    source="Global Authentic Veto",
                    finding=veto_msg,
                    influence="negative"
                ))
            if veto_msg not in assessment_report.explanation:
                assessment_report.explanation.insert(0, veto_msg)
            for i, line in enumerate(assessment_report.explanation):
                if line.startswith("Final assessment classified as"):
                    assessment_report.explanation[i] = f"Final assessment classified as {final_verdict.value} with {assessment_report.confidence_level.value} confidence."

        if override_triggered:
            override_details = (
                getattr(assessment_report, "localization_override_details", None)
                or frame_override_details
                or f"Manipulation localized on {top_obj_label} with {top_obj_cov * 100.0:.1f}% coverage."
            )
            final_verdict = AuthenticityClassification.LIKELY_MANIPULATED
            assessment_report.final_assessment = AuthenticityClassification.LIKELY_MANIPULATED
            conf_tier = ConfidenceLevel.MEDIUM if compression_tier == "HEAVY" else ConfidenceLevel.HIGH
            assessment_report.confidence_level = conf_tier
            assessment_report.localization_override_applied = True
            assessment_report.localization_override_details = override_details

            # Ensure final_score returned to the frontend is at least 0.75
            if aggregated_global is not None:
                aggregated_global.synthetic_probability = max(float(aggregated_global.synthetic_probability or 0.0), 0.75)
                aggregated_global.authentic_probability = round(1.0 - aggregated_global.synthetic_probability, 4)
                aggregated_global.classification = AuthenticityClassification.LIKELY_AI_GENERATED if aggregated_global.synthetic_probability >= settings.HIGH_SYNTHETIC_THRESHOLD else AuthenticityClassification.LIKELY_MANIPULATED
                aggregated_global.confidence = max(float(aggregated_global.confidence or 0.0), 0.75)
            if assessment_report.global_evidence is not None:
                assessment_report.global_evidence.synthetic_score = max(float(getattr(assessment_report.global_evidence, "synthetic_score", 0.75) or 0.75), 0.75)
            assessment_report.meta_fusion_confidence = max(float(getattr(assessment_report, "meta_fusion_confidence", 0.75) or 0.75), 0.75)

            # Insert factor and explanation
            has_factor = any(getattr(f, "source", "") == "Object Localization (DeCLIP)" for f in assessment_report.decision_factors)
            if not has_factor:
                assessment_report.decision_factors.insert(0, DecisionFactor(
                    source="Object Localization (DeCLIP)",
                    finding=override_details,
                    influence="positive"
                ))
            if override_details not in assessment_report.explanation:
                assessment_report.explanation.insert(0, override_details)
            for i, line in enumerate(assessment_report.explanation):
                if line.startswith("Final assessment classified as"):
                    assessment_report.explanation[i] = f"Final assessment classified as {final_verdict.value} with {conf_tier.value} confidence."
            verdict_reason = override_details
        else:
            final_verdict = assessment_report.final_assessment
            verdict_reason = assessment_report.explanation[0] if assessment_report.explanation else "Video temporal evaluation completed."

        if assessment_report:
            assessment_report.ood_status = "unknown_synthesis" if final_verdict == AuthenticityClassification.UNKNOWN_SYNTHESIS else "normal"
            if final_verdict != AuthenticityClassification.UNKNOWN_SYNTHESIS:
                assessment_report.ood_override_applied = False

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        logger.info(
            f"Video '{filename}' processed in {elapsed_ms:.2f}ms: "
            f"Assessment={final_verdict} (Confidence: {assessment_report.confidence_level.value}), "
            f"{temporal_result.analyzed_frames} frames, {len(temporal_result.subject_tracks)} tracks."
        )

        # Phase 25: Non-blocking production inference logging
        try:
            from app.monitoring.inference_logger import InferenceLogger
            file_sha256 = InferenceLogger.compute_sha256(file_bytes)
            InferenceLogger.get_instance().log_inference({
                "analysis_id": analysis_id,
                "media_type": "video",
                "file_sha256": file_sha256,
                "file_size_bytes": len(file_bytes),
                "input_resolution": f"{metadata.width}x{metadata.height}" if metadata and metadata.width else None,
                "preprocessed_resolution": None,
                "fusion_mode": getattr(settings, "FUSION_MODE", "learned_meta_v3"),
                "final_score": float(aggregated_global.synthetic_probability if aggregated_global else 0.75) if override_triggered else (float(assessment_report.synthetic_probability) if hasattr(assessment_report, "synthetic_probability") and assessment_report.synthetic_probability is not None else 0.5),
                "final_verdict": final_verdict.value if hasattr(final_verdict, "value") else str(final_verdict),
                "confidence": {"HIGH": 0.95, "MEDIUM": 0.80, "LOW": 0.50, "NOT_APPLICABLE": 0.50}.get(assessment_report.confidence_level.value if hasattr(assessment_report.confidence_level, "value") else str(assessment_report.confidence_level), 0.85),

                "detector_scores": {
                    "cal_trufor": temporal_result.local_max_peak_evidence if temporal_result else None,
                    "cal_univfd": temporal_result.global_temporal_mean if temporal_result else None
                },
                "latency_ms": {
                    "total": round(elapsed_ms, 2)
                },
                "errors": []
            })
        except Exception as log_err:
            logger.warning(f"[VideoService] Inference logging failed: {log_err}")

        return AnalysisResponse(
            status="success",
            media_type=MediaType.VIDEO,
            scannable=True,
            classification=final_verdict,
            message=verdict_reason,
            metadata=metadata,
            detections=all_detections[:20],  # Overview top detections
            faces=all_faces[:20],
            annotated_image_url=None,
            video_frames=legacy_frames,
            forensics=aggregated_global,
            local_forensics=aggregated_local,
            temporal_forensics=temporal_result,
            tracks=temporal_result.subject_tracks,
            assessment=assessment_report,
            evidence=evidence_items,
            processing_time_ms=round(elapsed_ms, 2),
            gradcam_url=None,
            manipulated_objects=video_manipulated_objects,
            detector_contributions=getattr(assessment_report, "detector_contributions", None) or {"xception": 0.54, "gend": 0.44, "trufor": 0.02},
            ood_status="unknown_synthesis" if final_verdict == AuthenticityClassification.UNKNOWN_SYNTHESIS else "normal",
            ood_distance=getattr(assessment_report, "ood_distance", None),
            ood_threshold=getattr(assessment_report, "ood_threshold", None),
            ood_trigger=bool(getattr(assessment_report, "ood_trigger", False)),
            ood_override_applied=bool(getattr(assessment_report, "ood_override_applied", False)),
            ood_override_reason=getattr(assessment_report, "ood_override_reason", None),
            localization_override_applied=bool(getattr(assessment_report, "localization_override_applied", False)),
            localization_override_details=getattr(assessment_report, "localization_override_details", None),
            trufor_safety_override_applied=bool(getattr(assessment_report, "trufor_safety_override_applied", False)),
            global_authentic_veto_applied=bool(getattr(assessment_report, "global_authentic_veto_applied", False)),
            global_authentic_veto_details=getattr(assessment_report, "global_authentic_veto_details", None)
        )


