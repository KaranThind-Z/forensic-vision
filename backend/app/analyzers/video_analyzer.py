import time
import os
import cv2
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from app.core.config import settings
from app.core.logging_config import logger
from app.schemas.analysis import (
    AuthenticityClassification,
    DetectionItem,
    FaceItem,
    GlobalForensicResult,
    LocalForensicResult,
    QualityMetrics,
    SuspiciousRegion,
    SubjectForensicAssociation,
    VideoFrameForensic,
    SubjectTrack,
    TimelinePoint,
    TemporalForensicResult,
    EvidenceItem,
    ManipulatedObjectItem,
)
from app.models.localization_detector import LocalizationDetector
from app.services.validation import ValidationService
from app.analyzers.content_analyzer import ContentAnalyzer
from app.analyzers.forensic_analyzer import ForensicAnalyzer
from app.analyzers.local_forensic_analyzer import LocalForensicAnalyzer


class VideoAnalyzer:
    """
    Phase 5: Video Temporal Forensic Analysis Coordinator.
    Performs deterministic frame sampling, frame-level error-isolated multi-model forensic execution,
    lightweight cross-frame subject tracking, temporal statistics aggregation, and anomaly timeline generation.
    """

    def __init__(self):
        self.content_analyzer = ContentAnalyzer()
        self.global_forensic_analyzer = ForensicAnalyzer()
        self.local_forensic_analyzer = LocalForensicAnalyzer()
        self._gend_adapter = None

    def _get_gend_adapter(self):
        """
        Lazily initializes and caches GenDAdapter for the video cascade filter.
        """
        if self._gend_adapter is None:
            try:
                from app.services.image_service import ImageService
                if hasattr(ImageService, "_gend_adapter") and ImageService._gend_adapter is not None:
                    self._gend_adapter = ImageService._gend_adapter
                else:
                    from evaluation.zero_training_detectors.image.gend_adapter import GenDAdapter
                    self._gend_adapter = GenDAdapter(device="cpu")
                    ImageService._gend_adapter = self._gend_adapter
            except Exception as e:
                logger.warning(f"[video] Could not load GenDAdapter for cascade: {e}")
                self._gend_adapter = False
        return self._gend_adapter if self._gend_adapter is not False else None

    @staticmethod
    def calculate_sampling_indices(frame_count: int, fps: float, max_frames: int, sample_fps: float) -> List[int]:
        """
        Determines deterministic frame indices to sample from a video.
        Ensures frame 0 (start) and frame_count-1 (end) are captured, distributed evenly across duration.
        """
        if frame_count <= 0:
            return [0]

        if frame_count <= max_frames:
            return list(range(frame_count))

        effective_fps = fps if fps > 0 else 30.0
        frame_step = max(1, int(round(effective_fps / sample_fps)))
        step_indices = list(range(0, frame_count, frame_step))

        if len(step_indices) <= max_frames:
            if step_indices[-1] != frame_count - 1:
                step_indices.append(frame_count - 1)
            return sorted(list(set(step_indices)))

        # Subsample evenly with np.linspace ensuring first (0) and last (frame_count - 1) frames
        lin_indices = np.linspace(0, frame_count - 1, num=max_frames, dtype=int).tolist()
        return sorted(list(set(lin_indices)))

    @staticmethod
    def _compute_iou(bbox1: List[float], bbox2: List[float]) -> float:
        """Computes Intersection over Union (IoU) between two bounding boxes [x1, y1, x2, y2]."""
        x1_a, y1_a, x2_a, y2_a = bbox1
        x1_b, y1_b, x2_b, y2_b = bbox2

        inter_x1 = max(x1_a, x1_b)
        inter_y1 = max(y1_a, y1_b)
        inter_x2 = min(x2_a, x2_b)
        inter_y2 = min(y2_a, y2_b)

        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        area_a = max(0.0, x2_a - x1_a) * max(0.0, y2_a - y1_a)
        area_b = max(0.0, x2_b - x1_b) * max(0.0, y2_b - y1_b)
        union_area = area_a + area_b - inter_area

        if union_area <= 0:
            return 0.0
        return inter_area / union_area

    @staticmethod
    def _compute_bbox_manipulation_coverage(
        bbox: List[Union[int, float]],
        local_forensics: Optional[LocalForensicResult],
        det_id: Optional[int] = None
    ) -> float:
        """
        Computes spatial overlap ratio between bounding box and forensic manipulation anomalies.
        Checks both subject associations and suspicious region coordinates.
        """
        if not local_forensics or not bbox or len(bbox) < 4:
            return 0.0

        cov = 0.0
        # Compute spatial intersection against high-confidence suspicious regions
        if local_forensics.suspicious_regions:
            dx1, dy1, dx2, dy2 = [float(v) for v in bbox[:4]]
            dw, dh = dx2 - dx1, dy2 - dy1
            d_area = max(1.0, dw * dh)
            # A subject or face must have meaningful size (at least 45x45 pixels) to evaluate manipulation coverage
            if dw >= 45 and dh >= 45:
                for reg in local_forensics.suspicious_regions:
                    if getattr(reg, "peak_manipulation_score", 0.0) < 0.65:
                        continue
                    rx, ry, rw, rh = [float(v) for v in reg.bbox]
                    rx2, ry2 = rx + rw, ry + rh
                    ix1, iy1 = max(dx1, rx), max(dy1, ry)
                    ix2, iy2 = min(dx2, rx2), min(dy2, ry2)
                    if ix2 > ix1 and iy2 > iy1:
                        inter_area = (ix2 - ix1) * (iy2 - iy1)
                        cov = max(cov, inter_area / d_area)

        return min(1.0, max(0.0, cov))

    def track_subjects_across_frames(
        self,
        frames: List[VideoFrameForensic],
        total_sampled_frames: int
    ) -> List[SubjectTrack]:
        """
        Lightweight tracker: Associates detected objects/persons across sampled video frames
        using class consistency, spatial IoU, and centroid proximity.
        """
        active_tracks: List[Dict[str, Any]] = []
        next_track_id = 1

        for frame in frames:
            if not frame.scannable or frame.status != "SUCCESS":
                continue

            frame_dets = list(frame.detections or [])
            frame_faces = list(frame.faces or [])
            matched_det_indices = set()

            # Ensure any detected face without an associated detection has a synthesized person detection
            assoc_face_ids = {d.associated_face_id for d in frame_dets if d.associated_face_id is not None}
            max_det_id = max([d.id for d in frame_dets], default=0)
            for face in frame_faces:
                if face.face_id not in assoc_face_ids:
                    fw = face.bbox[2] - face.bbox[0]
                    fh = face.bbox[3] - face.bbox[1]
                    # Filter out tiny noise speckles (< 45x45 pixels or confidence < 0.85)
                    if fw < 45 or fh < 45 or (face.confidence or 0.0) < 0.85:
                        continue
                    max_det_id += 1
                    frame_dets.append(
                        DetectionItem(
                            id=max_det_id,
                            class_name="person",
                            class_id=0,
                            category="person",
                            confidence=round(float(face.confidence), 4) if face.confidence is not None else 0.85,
                            bbox=face.bbox,
                            face_detected=True,
                            associated_face_id=face.face_id,
                            attributes={"synthesized_from_face": True}
                        )
                    )
                    assoc_face_ids.add(face.face_id)

            # Attempt to match existing active tracks to current frame detections
            for track in active_tracks:
                best_iou = 0.0
                best_det_idx = -1

                for idx, det in enumerate(frame_dets):
                    if idx in matched_det_indices:
                        continue
                    if det.category != track["category"] or det.class_name != track["class_name"]:
                        continue

                    iou = self._compute_iou(track["last_bbox"], det.bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_det_idx = idx

                if best_iou >= 0.20 and best_det_idx >= 0:
                    # Match found
                    matched_det_indices.add(best_det_idx)
                    matched_det = frame_dets[best_det_idx]
                    track["last_bbox"] = matched_det.bbox
                    track["last_seen_timestamp"] = frame.timestamp_sec
                    track["frames_visible"] += 1
                    track["confidences"].append(matched_det.confidence)

                    # Track manipulation coverage for matched subject
                    det_cov = self._compute_bbox_manipulation_coverage(matched_det.bbox, frame.local_forensics, matched_det.id)
                    track.setdefault("coverages", []).append(det_cov)
                    track["max_coverage"] = max(track.get("max_coverage", 0.0), det_cov)

                    # Check face
                    if matched_det.category == "person" and matched_det.associated_face_id is not None:
                        for face in frame_faces:
                            if face.face_id == matched_det.associated_face_id:
                                track["faces"].append(face)
                                f_cov = self._compute_bbox_manipulation_coverage(face.bbox, frame.local_forensics)
                                track.setdefault("face_coverages", []).append(f_cov)
                                track["face_max_coverage"] = max(track.get("face_max_coverage", 0.0), f_cov)

                    # Check anomaly overlap
                    has_assoc_overlap = (
                        frame.local_forensics and frame.local_forensics.subject_associations and
                        any(assoc.subject_id == matched_det.id and assoc.overlap_percentage > 5.0 for assoc in frame.local_forensics.subject_associations)
                    )
                    if det_cov > 0.05 or has_assoc_overlap:
                        track["anomaly_overlap_frames"] += 1

            # Create new tracks for unmatched detections
            for idx, det in enumerate(frame_dets):
                if idx not in matched_det_indices:
                    det_cov = self._compute_bbox_manipulation_coverage(det.bbox, frame.local_forensics, det.id)
                    new_track = {
                        "track_id": next_track_id,
                        "category": det.category,
                        "class_name": det.class_name,
                        "first_seen_timestamp": frame.timestamp_sec,
                        "last_seen_timestamp": frame.timestamp_sec,
                        "frames_visible": 1,
                        "last_bbox": det.bbox,
                        "confidences": [det.confidence],
                        "faces": [],
                        "coverages": [det_cov],
                        "max_coverage": det_cov,
                        "face_coverages": [],
                        "face_max_coverage": 0.0,
                        "anomaly_overlap_frames": 1 if det_cov > 0.05 else 0,
                    }
                    if det.category == "person" and det.associated_face_id is not None:
                        for face in frame_faces:
                            if face.face_id == det.associated_face_id:
                                new_track["faces"].append(face)
                                f_cov = self._compute_bbox_manipulation_coverage(face.bbox, frame.local_forensics)
                                new_track["face_coverages"].append(f_cov)
                                new_track["face_max_coverage"] = f_cov

                    if new_track["anomaly_overlap_frames"] == 0 and frame.local_forensics and frame.local_forensics.subject_associations:
                        for assoc in frame.local_forensics.subject_associations:
                            if assoc.subject_id == det.id and assoc.overlap_percentage > 5.0:
                                new_track["anomaly_overlap_frames"] += 1
                                break

                    active_tracks.append(new_track)
                    next_track_id += 1

        self._last_active_tracks = active_tracks

        # Format into SubjectTrack models
        subject_tracks: List[SubjectTrack] = []
        for track in active_tracks:
            avg_conf = float(np.mean(track["confidences"])) if track["confidences"] else 0.0
            face_count = len(track["faces"])

            # Demographic summary without sensitive attributes
            demographic_summary = None
            if face_count > 0:
                ages = [f.approximate_age for f in track["faces"] if f.approximate_age is not None]
                genders = [f.appearance_based_gender_estimate for f in track["faces"] if f.appearance_based_gender_estimate]
                mean_age = float(np.mean(ages)) if ages else None
                modal_gender = max(set(genders), key=genders.count) if genders else None

                demographic_summary = {
                    "face_samples": face_count,
                    "approximate_age_mean": round(mean_age, 1) if mean_age else None,
                    "appearance_based_gender_estimate": modal_gender,
                    "notes": "Appearance-based estimates aggregated across visible frames; not biological fact."
                }

            overlap_pct = round((track["anomaly_overlap_frames"] / max(1, track["frames_visible"])) * 100.0, 1)

            if track["anomaly_overlap_frames"] > 0:
                interpretation = (
                    f"Forensic anomaly overlaps this tracked {track['category']} "
                    f"({track['class_name']} #{track['track_id']}) in "
                    f"{track['anomaly_overlap_frames']}/{track['frames_visible']} visible frames ({overlap_pct}%)."
                )
            else:
                interpretation = (
                    f"No localized forensic anomalies observed overlapping tracked {track['category']} "
                    f"({track['class_name']} #{track['track_id']}) across {track['frames_visible']} visible frames."
                )

            subject_tracks.append(
                SubjectTrack(
                    track_id=track["track_id"],
                    category=track["category"],
                    class_name=track["class_name"],
                    first_seen_timestamp=track["first_seen_timestamp"],
                    last_seen_timestamp=track["last_seen_timestamp"],
                    frames_visible=track["frames_visible"],
                    total_sampled_frames=total_sampled_frames,
                    average_confidence=round(avg_conf, 4),
                    face_detected_count=face_count,
                    demographic_summary=demographic_summary,
                    anomaly_overlap_frames=track["anomaly_overlap_frames"],
                    anomaly_overlap_pct=overlap_pct,
                    interpretation=interpretation
                )
            )

        # Sort by visibility count descending
        subject_tracks.sort(key=lambda t: t.frames_visible, reverse=True)
        return subject_tracks

    def build_manipulated_objects(
        self,
        frames: List[VideoFrameForensic],
        subject_tracks: List[SubjectTrack]
    ) -> List[ManipulatedObjectItem]:
        """
        Computes video-level object manipulation findings matching the image pipeline.
        For each tracked subject and associated face, computes the maximum manipulation coverage
        across all sampled frames.
        """
        active_tracks = getattr(self, "_last_active_tracks", [])
        track_map = {t["track_id"]: t for t in active_tracks}

        # Check total suspicious regions across all frames
        total_regions = sum(len(f.suspicious_regions) for f in frames if f.suspicious_regions)

        manipulated_objects: List[ManipulatedObjectItem] = []

        for st in subject_tracks:
            t_data = track_map.get(st.track_id, {})
            last_bbox = t_data.get("last_bbox", [0, 0, 100, 100])
            cov_list = t_data.get("coverages", [])
            raw_cov = float(np.mean(cov_list)) if cov_list else 0.0
            max_cov = float(t_data.get("max_coverage", 0.0))
            frames_with_high_cov = sum(1 for c in cov_list if c > 0.70)

            face_max_cov = float(t_data.get("face_max_coverage", 0.0))
            is_valid_track = (st.frames_visible >= 2 or face_max_cov > 0.70)
            eff_max_cov = max(max_cov if is_valid_track else 0.0, face_max_cov)

            # Priority 0: If max_coverage > 0.70 on any frame, enforce override coverage
            if total_regions == 0:
                cov = 0.0
            elif eff_max_cov > 0.70:
                cov = eff_max_cov
            else:
                cov = raw_cov

            status = LocalizationDetector.categorize_manipulation(cov)

            lbl = f"{st.class_name} #{st.track_id}"
            item_attrs: Dict[str, Any] = {
                "category": st.category,
                "track_id": st.track_id,
                "frames_visible": st.frames_visible,
                "anomaly_overlap_frames": st.anomaly_overlap_frames,
                "coverage_percent": round(cov * 100.0, 1),
                "frames_with_high_coverage": frames_with_high_cov,
                "mean_coverage": round(raw_cov, 4),
                "max_coverage": round(eff_max_cov, 4),
            }
            if total_regions == 0:
                item_attrs["reason"] = "No localized manipulation detected (0 TruFor regions detected)"

            manipulated_objects.append(
                ManipulatedObjectItem(
                    id=st.track_id,
                    label=lbl,
                    bbox=[int(round(v)) for v in last_bbox],
                    confidence=round(st.average_confidence, 4) if st.average_confidence is not None else 0.85,
                    manipulation_coverage=round(cov, 4),
                    status=status,
                    attributes=item_attrs,
                    frames_with_high_coverage=frames_with_high_cov,
                    mean_coverage=round(raw_cov, 4)
                )
            )

            # If track has faces, include the associated face finding
            faces = t_data.get("faces", [])
            if faces:
                last_face = faces[-1]
                face_cov_list = t_data.get("face_coverages", [])
                raw_face_cov = float(np.mean(face_cov_list)) if face_cov_list else 0.0
                face_max_cov = float(t_data.get("face_max_coverage", 0.0))
                face_frames_with_high_cov = sum(1 for c in face_cov_list if c > 0.70)

                # Priority 0: If face_max_cov > 0.70, enforce override coverage
                if total_regions == 0:
                    face_cov = 0.0
                elif face_max_cov > 0.70:
                    face_cov = face_max_cov
                else:
                    face_cov = raw_face_cov

                face_status = LocalizationDetector.categorize_manipulation(face_cov)

                face_attrs: Dict[str, Any] = {
                    "category": "face",
                    "associated_subject_id": st.track_id,
                    "gender": last_face.appearance_based_gender_estimate,
                    "age": last_face.approximate_age,
                    "coverage_percent": round(face_cov * 100.0, 1),
                    "frames_with_high_coverage": face_frames_with_high_cov,
                    "mean_coverage": round(raw_face_cov, 4),
                    "max_coverage": round(face_max_cov, 4),
                }
                if total_regions == 0:
                    face_attrs["reason"] = "No localized manipulation detected (0 TruFor regions detected)"

                manipulated_objects.append(
                    ManipulatedObjectItem(
                        id=None,
                        label=f"Face (Subject #{st.track_id})",
                        bbox=[int(round(v)) for v in last_face.bbox],
                        confidence=round(float(last_face.confidence), 4) if last_face.confidence is not None else 0.90,
                        manipulation_coverage=round(face_cov, 4),
                        status=face_status,
                        attributes=face_attrs,
                        frames_with_high_coverage=face_frames_with_high_cov,
                        mean_coverage=round(raw_face_cov, 4)
                    )
                )

        # Fallback if no subject tracks could be formed but TruFor identified confident suspicious regions
        if len(manipulated_objects) == 0 and total_regions > 0:
            all_regions = []
            for f in frames:
                if f.suspicious_regions:
                    for r in f.suspicious_regions:
                        all_regions.append((r, f.timestamp_sec))
            if all_regions:
                all_regions.sort(key=lambda x: getattr(x[0], "peak_manipulation_score", 0.0), reverse=True)
                top_reg, _ = all_regions[0]
                peak_score = float(getattr(top_reg, "peak_manipulation_score", 0.0))
                rx, ry, rw, rh = [float(v) for v in top_reg.bbox]
                cov = peak_score if peak_score > 0.70 else 0.5
                manipulated_objects.append(
                    ManipulatedObjectItem(
                        id=1,
                        label="Focal Anomaly Region #1",
                        bbox=[int(rx), int(ry), int(rx + rw), int(ry + rh)],
                        confidence=round(peak_score, 4),
                        manipulation_coverage=round(cov, 4),
                        status=LocalizationDetector.categorize_manipulation(cov),
                        attributes={
                            "category": "localized_anomaly",
                            "track_id": 1,
                            "coverage_percent": round(cov * 100.0, 1),
                            "max_coverage": round(cov, 4),
                            "peak_score": round(peak_score, 4),
                            "reason": f"Localized forensic anomaly detected (peak evidence: {peak_score:.2f})."
                        },
                        frames_with_high_coverage=1 if cov > 0.70 else 0,
                        mean_coverage=round(cov, 4)
                    )
                )

        logger.info(
            f"[VideoAnalyzer] Built {len(manipulated_objects)} manipulated object items "
            f"across {len(subject_tracks)} tracks (total regions={total_regions})."
        )
        return manipulated_objects

    def _evaluate_temporal_consistency(
        self,
        valid_frames: List[VideoFrameForensic]
    ) -> Tuple[str, str]:
        """
        Evaluates temporal consistency and anomaly behavior across analyzed frames.
        Returns (temporal_consistency, anomaly_behavior).
        """
        if len(valid_frames) < 2:
            return "INSUFFICIENT_DATA", "NONE"

        # Check global synthetic score trajectory
        synth_scores = [
            f.global_forensics.synthetic_probability
            for f in valid_frames
            if f.global_forensics is not None and f.global_forensics.synthetic_probability is not None
        ]
        
        # Check suspicious frame sequence
        suspicious_flags = [f.is_suspicious_frame for f in valid_frames]
        suspicious_count = sum(1 for s in suspicious_flags if s)

        # 1. Consistency evaluation
        if synth_scores and len(synth_scores) >= 2:
            score_std = float(np.std(synth_scores))
            if score_std < 0.12:
                consistency = "STABLE"
            elif score_std < 0.25:
                consistency = "CHANGING"
            else:
                consistency = "INTERMITTENT"
        else:
            consistency = "STABLE"

        # 2. Anomaly behavior evaluation
        if suspicious_count == 0:
            behavior = "NONE"
        elif suspicious_count == 1:
            behavior = "TRANSIENT"
        else:
            # Check for consecutive suspicious runs
            max_consecutive = 0
            curr_consecutive = 0
            for s in suspicious_flags:
                if s:
                    curr_consecutive += 1
                    max_consecutive = max(max_consecutive, curr_consecutive)
                else:
                    curr_consecutive = 0

            if max_consecutive >= settings.TEMPORAL_PERSISTENCE_MIN_CONSECUTIVE:
                behavior = "PERSISTENT"
            else:
                behavior = "INTERMITTENT"

        return consistency, behavior

    def _determine_video_verdict(
        self,
        analyzed_count: int,
        global_mean: Optional[float],
        global_max: Optional[float],
        local_suspicious_pct: float,
        global_suspicious_pct: float,
        anomaly_behavior: str
    ) -> Tuple[AuthenticityClassification, str]:
        """
        Multi-factor temporal evidence fusion to determine the overall video verdict.
        Rules:
        - If < 2 valid frames: INDETERMINATE (insufficient frames).
        - If persistent localized anomalies (local suspicious ratio >= 30%) -> LIKELY_MANIPULATED.
        - If persistent whole-image AI generation (global mean >= 0.65 or global suspicious ratio >= 50%) -> LIKELY_AI_GENERATED.
        - If low global evidence (mean <= 0.35) and low local anomalies (< 15%) -> LIKELY_AUTHENTIC.
        - Otherwise -> INDETERMINATE.
        """
        if analyzed_count < settings.VIDEO_MIN_FRAMES_FOR_ANALYSIS:
            return (
                AuthenticityClassification.INDETERMINATE,
                "Insufficient valid sampled frames were available for definitive temporal forensic analysis."
            )

        # Whole-Image Synthetic / Semantic Priority
        if (global_mean is not None and global_mean >= settings.HIGH_SYNTHETIC_THRESHOLD) or global_suspicious_pct >= 50.0:
            return (
                AuthenticityClassification.LIKELY_AI_GENERATED,
                f"Temporal forensic analysis detected high synthetic generation likelihood (temporal mean: {global_mean*100:.1f}%)."
            )

        # Single transient anomaly observation note -> INDETERMINATE with cautionary note
        if anomaly_behavior == "TRANSIENT":
            return (
                AuthenticityClassification.INDETERMINATE,
                "A transient isolated forensic anomaly was observed on a single frame, which does not meet persistence thresholds for a definitive manipulation verdict."
            )

        # Authentic Confidence
        if (global_mean is not None and global_mean <= settings.LOW_SYNTHETIC_THRESHOLD) and anomaly_behavior != "PERSISTENT":
            return (
                AuthenticityClassification.LIKELY_AUTHENTIC,
                f"Temporal forensic analysis indicates media consistency with authentic capture (mean synthetic likelihood: {global_mean*100:.1f}%)."
            )

        return (
            AuthenticityClassification.INDETERMINATE,
            "Temporal forensic evidence is mixed or indeterminate across the analyzed video timeline."
        )

    def analyze_video_stream(
        self,
        video_path: Path,
        fps: float,
        frame_count: int,
        analysis_id: str,
        compression_tier: Optional[str] = "HEAVY",
        estimated_q: Optional[int] = None
    ) -> TemporalForensicResult:
        """
        Performs full Phase 5 video temporal analysis on an uploaded video file.
        """
        start_time = time.perf_counter()
        logger.info(f"Initiating video temporal forensic analysis for: {video_path.name} (fps={fps}, frames={frame_count})")

        effective_max_frames = 8 if getattr(settings, "VIDEO_FAST_MODE", False) else settings.VIDEO_FORENSIC_MAX_FRAMES
        sample_indices = self.calculate_sampling_indices(
            frame_count=frame_count,
            fps=fps,
            max_frames=effective_max_frames,
            sample_fps=settings.VIDEO_FORENSIC_SAMPLE_FPS
        )
        logger.info(f"[video] Fast mode: {'ENABLED (sampling 8 frames)' if getattr(settings, 'VIDEO_FAST_MODE', False) else 'DISABLED (sampling 20 frames)'}. Selected {len(sample_indices)} frames.")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"Failed to open video stream at: {video_path}")
            return TemporalForensicResult(
                available=False,
                status="ERROR",
                total_sampled_frames=len(sample_indices),
                analyzed_frames=0,
                failed_frames=len(sample_indices),
                sampling_rate_fps=settings.VIDEO_FORENSIC_SAMPLE_FPS,
                notes=["Unable to open video container for frame decoding."]
            )

        effective_fps = fps if fps > 0 else 30.0
        frame_records: List[VideoFrameForensic] = []
        timeline_points: List[TimelinePoint] = []
        representative_urls: List[str] = []
        gend_scores: List[float] = []

        total_sampled = len(sample_indices)
        failed_count = 0
        representative_middle_frame: Optional[np.ndarray] = None
        sampled_frames_list: List[np.ndarray] = []

        # Create output directory for representative video frame artifacts
        video_artifact_dir = settings.RESULTS_DIR / "forensic" / analysis_id
        video_artifact_dir.mkdir(parents=True, exist_ok=True)

        for seq_idx, f_idx in enumerate(sample_indices):
            timestamp_sec = round(float(f_idx) / effective_fps, 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ret, frame_bgr = cap.read()

            if not ret or frame_bgr is None:
                failed_count += 1
                logger.warning(f"Frame #{f_idx} (t={timestamp_sec}s) decode failed; isolating frame error.")
                frame_records.append(
                    VideoFrameForensic(
                        frame_index=int(f_idx),
                        timestamp_sec=timestamp_sec,
                        width=0,
                        height=0,
                        scannable=False,
                        status="ANALYSIS_ERROR",
                        error_message="Frame decode failure in video stream.",
                        is_suspicious_frame=False
                    )
                )
                timeline_points.append(
                    TimelinePoint(
                        frame_index=int(f_idx),
                        timestamp_sec=timestamp_sec,
                        status="UNAVAILABLE",
                        description="Frame decode error; skipped."
                    )
                )
                continue

            fh, fw = frame_bgr.shape[:2]

            # Step B: Pre-scale frames before inference (max(H, W) <= 1024)
            max_dim = max(fh, fw)
            if max_dim > 1024:
                scale_factor = 1024.0 / float(max_dim)
                target_w = int(round(fw * scale_factor))
                target_h = int(round(fh * scale_factor))
                inference_frame = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
            else:
                scale_factor = 1.0
                inference_frame = frame_bgr

            # Capture middle representative frame for OOD check
            if seq_idx == total_sampled // 2:
                representative_middle_frame = inference_frame.copy()
            sampled_frames_list.append(inference_frame)

            # 1. Per-frame Scannability Check
            scannable, scannable_reason, _ = ValidationService.inspect_image_quality(
                inference_frame, inference_frame.nbytes, f"frame_{f_idx}.jpg"
            )

            if not scannable:
                logger.info(f"Frame #{f_idx} (t={timestamp_sec}s) unscannable: {scannable_reason}. Skipping forensics.")
                frame_records.append(
                    VideoFrameForensic(
                        frame_index=int(f_idx),
                        timestamp_sec=timestamp_sec,
                        width=fw,
                        height=fh,
                        scannable=False,
                        status="SKIPPED",
                        error_message=scannable_reason,
                        is_suspicious_frame=False
                    )
                )
                timeline_points.append(
                    TimelinePoint(
                        frame_index=int(f_idx),
                        timestamp_sec=timestamp_sec,
                        status="UNAVAILABLE",
                        description=f"Unscannable: {scannable_reason}"
                    )
                )
                continue

            # 2. Frame-level Isolated Forensic Execution
            try:
                # A. Content Analysis (YOLO26 + InsightFace)
                dets, faces = self.content_analyzer.analyze_image_content(inference_frame)

                # B. Global Forensic Analysis (UnivFD)
                global_res = self.global_forensic_analyzer.analyze_image_forensics(inference_frame)
                univfd_score = global_res.synthetic_probability if global_res else 0.0

                # Step C: Cascade Pattern - Evaluate all sampled video frames for local manipulation evidence
                cascade_threshold = getattr(settings, "VIDEO_CASCADE_TRUFOR_SKIP_THRESHOLD", 0.0)
                skip_trufor = False

                gend_score = None
                gend_adapter = self._get_gend_adapter()
                if gend_adapter:
                    try:
                        from PIL import Image
                        pil_frame = Image.fromarray(cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB))
                        raw_gend = float(gend_adapter.predict_image(pil_frame))
                        gend_score = raw_gend
                        gend_scores.append(gend_score)
                    except Exception as gend_err:
                        logger.warning(f"[video] GenD evaluation failed on frame #{f_idx}: {gend_err}")
                        gend_score = None

                if univfd_score < cascade_threshold and (gend_score is not None and gend_score < cascade_threshold):
                    skip_trufor = True
                    logger.info(f"[video] Frame {f_idx} skipped (fast models confident authentic)")

                # C. Local Forensic Analysis (TruFor)
                is_representative = (seq_idx == 0 or seq_idx == total_sampled - 1 or (seq_idx % 5 == 0))
                frame_analysis_id = f"{analysis_id}_f{f_idx}" if is_representative else f"temp_{f_idx}"

                if skip_trufor:
                    local_res = LocalForensicResult(
                        available=True,
                        status="SKIPPED_FAST_FILTER",
                        model_name=settings.LOCAL_FORENSIC_MODEL_NAME,
                        model_version="CVPR2023",
                        forgery_detection_score=0.0,
                        integrity_score=0.0,
                        mean_manipulation_score=0.0,
                        max_manipulation_score=0.0,
                        reliability_score=0.90,
                        reliability_tier="HIGH",
                        suspicious_regions=[],
                        subject_associations=[],
                        artifacts=None,
                        scope="LOCAL_MANIPULATION_LOCALIZATION",
                        processing_time_ms=0.0,
                        notes=["Frame skipped by fast cascade filter (fast models confident authentic)"]
                    )
                else:
                    # Align with training distribution (extract_ffpp_features): raw TruFor without over-aggressive video damping
                    local_res = self.local_forensic_analyzer.analyze_local_forensics(
                        image_bgr=inference_frame,
                        detections=dets,
                        faces=faces,
                        analysis_id=frame_analysis_id,
                        compression_tier=None,
                        estimated_q=None
                    )

                # Determine if this frame is suspicious
                # Use max_manipulation_score for peak local evidence, aggregated temporally with Top-K Mean
                peak_local = local_res.max_manipulation_score if local_res.max_manipulation_score is not None else (local_res.forgery_detection_score or 0.0)
                synth_score = univfd_score
                is_suspicious = (peak_local >= settings.LOCAL_FORENSIC_HIGH_EVIDENCE_THRESHOLD) or (synth_score >= settings.HIGH_SYNTHETIC_THRESHOLD)

                # Anomaly pixel coverage
                inf_h, inf_w = inference_frame.shape[:2]
                coverage_pct = 0.0
                if local_res.suspicious_regions and inf_h > 0 and inf_w > 0:
                    total_anomaly_px = sum(r.area_pixels for r in local_res.suspicious_regions)
                    coverage_pct = round((total_anomaly_px / float(inf_h * inf_w)) * 100.0, 2)

                if is_representative and local_res.artifacts and local_res.artifacts.overlay_url:
                    representative_urls.append(local_res.artifacts.overlay_url)

                # Rescale bounding boxes back to original video dimensions (fw, fh) for UI preview
                if scale_factor < 1.0:
                    disp_dets = []
                    for d in dets:
                        d_dict = d.model_dump()
                        b = d_dict["bbox"]
                        d_dict["bbox"] = [b[0] / scale_factor, b[1] / scale_factor, b[2] / scale_factor, b[3] / scale_factor]
                        disp_dets.append(DetectionItem(**d_dict))

                    disp_faces = []
                    for f in faces:
                        f_dict = f.model_dump()
                        b = f_dict["bbox"]
                        f_dict["bbox"] = [b[0] / scale_factor, b[1] / scale_factor, b[2] / scale_factor, b[3] / scale_factor]
                        disp_faces.append(FaceItem(**f_dict))

                    disp_regions = []
                    for r in local_res.suspicious_regions:
                        r_dict = r.model_dump()
                        b = r_dict["bbox"]
                        r_dict["bbox"] = [
                            int(round(b[0] / scale_factor)),
                            int(round(b[1] / scale_factor)),
                            int(round(b[2] / scale_factor)),
                            int(round(b[3] / scale_factor))
                        ]
                        r_dict["area_pixels"] = int(round(r_dict["area_pixels"] / (scale_factor * scale_factor)))
                        disp_regions.append(SuspiciousRegion(**r_dict))
                else:
                    disp_dets = dets
                    disp_faces = faces
                    disp_regions = local_res.suspicious_regions

                frame_records.append(
                    VideoFrameForensic(
                        frame_index=int(f_idx),
                        timestamp_sec=timestamp_sec,
                        width=fw,
                        height=fh,
                        scannable=True,
                        status="SUCCESS",
                        detections=disp_dets,
                        faces=disp_faces,
                        global_forensics=global_res,
                        local_forensics=local_res,
                        suspicious_regions=disp_regions,
                        anomaly_pixel_coverage_pct=coverage_pct,
                        peak_local_evidence=round(peak_local, 4) if peak_local else None,
                        reliability_tier=local_res.reliability_tier,
                        is_suspicious_frame=is_suspicious,
                        artifacts=local_res.artifacts if is_representative else None
                    )
                )

                timeline_points.append(
                    TimelinePoint(
                        frame_index=int(f_idx),
                        timestamp_sec=timestamp_sec,
                        global_synthetic_score=round(synth_score, 4) if global_res else None,
                        forgery_detection_score=round(local_res.forgery_detection_score, 4) if local_res and local_res.forgery_detection_score is not None else (round(local_res.integrity_score, 4) if local_res and local_res.integrity_score is not None else None),
                        local_forgery_score=round(peak_local, 4) if peak_local else None,
                        local_integrity_score=round(local_res.forgery_detection_score, 4) if local_res and local_res.forgery_detection_score is not None else (round(local_res.integrity_score, 4) if local_res and local_res.integrity_score is not None else None),
                        peak_local_evidence=round(peak_local, 4) if peak_local else None,
                        anomaly_pixel_coverage_pct=coverage_pct,
                        status="ANOMALY" if is_suspicious else "NORMAL",
                        description=(
                            "Normal frame consistency (fast filter confident authentic)."
                            if skip_trufor else (
                                f"Peak local evidence: {peak_local:.2f}, global synth: {synth_score*100:.1f}%"
                                if is_suspicious else "Normal frame consistency."
                            )
                        )
                    )
                )

            except Exception as e:
                failed_count += 1
                logger.error(f"Isolated error processing frame #{f_idx} (t={timestamp_sec}s): {e}", exc_info=True)
                frame_records.append(
                    VideoFrameForensic(
                        frame_index=int(f_idx),
                        timestamp_sec=timestamp_sec,
                        width=fw,
                        height=fh,
                        scannable=True,
                        status="ANALYSIS_ERROR",
                        error_message=f"Forensic execution error: {str(e)}",
                        is_suspicious_frame=False
                    )
                )
                timeline_points.append(
                    TimelinePoint(
                        frame_index=int(f_idx),
                        timestamp_sec=timestamp_sec,
                        status="UNAVAILABLE",
                        description=f"Analysis error: {str(e)}"
                    )
                )

            # Periodic progress logging
            processed_count = seq_idx + 1
            if processed_count % 5 == 0 or processed_count == total_sampled:
                elapsed_sec = int(time.perf_counter() - start_time)
                logger.info(f"[video] Processed frame {processed_count}/{total_sampled}, elapsed {elapsed_sec}s")

        cap.release()

        # 3. Aggregate Temporal Statistics
        valid_frames = [f for f in frame_records if f.status == "SUCCESS"]
        analyzed_count = len(valid_frames)

        global_scores = [
            f.global_forensics.synthetic_probability
            for f in valid_frames
            if f.global_forensics is not None and f.global_forensics.synthetic_probability is not None
        ]
        local_forgeries = [
            (f.local_forensics.forgery_detection_score if f.local_forensics.forgery_detection_score is not None else f.local_forensics.integrity_score)
            for f in valid_frames
            if f.local_forensics is not None and (f.local_forensics.forgery_detection_score is not None or f.local_forensics.integrity_score is not None)
        ]
        local_peaks = [
            f.peak_local_evidence
            for f in valid_frames
            if f.peak_local_evidence is not None
        ]
        local_coverages = [f.anomaly_pixel_coverage_pct for f in valid_frames]

        k_top = 3
        global_mean = float(np.mean(sorted(global_scores, reverse=True)[:min(k_top, len(global_scores))])) if global_scores else None
        global_median = float(np.median(global_scores)) if global_scores else None
        global_max = float(np.max(global_scores)) if global_scores else None
        global_min = float(np.min(global_scores)) if global_scores else None
        global_suspicious_count = sum(1 for s in global_scores if s >= settings.HIGH_SYNTHETIC_THRESHOLD)
        global_suspicious_pct = round((global_suspicious_count / max(1, analyzed_count)) * 100.0, 2)

        # 2.3 Temporal mouth-score variance boost for subtle reenactments
        mouth_scores = []
        for f in valid_frames:
            if f.faces:
                for face in f.faces:
                    if hasattr(face, "attributes") and isinstance(face.attributes, dict):
                        m_sc = face.attributes.get("mouth_score")
                        if m_sc is not None:
                            mouth_scores.append(m_sc)
        if len(mouth_scores) >= 2 and global_mean is not None:
            mouth_std = float(np.std(mouth_scores))
            mouth_mean = float(np.mean(mouth_scores))
            if mouth_std > 0.12 and mouth_mean > 0.50:
                boosted_mean = min(1.0, global_mean + 0.15)
                logger.info(f"Temporal reenactment boost triggered: raw={global_mean:.4f}, boosted={boosted_mean:.4f} (mouth_std={mouth_std:.3f})")
                global_mean = boosted_mean

        local_mean_forgery = float(np.mean(sorted(local_forgeries, reverse=True)[:min(k_top, len(local_forgeries))])) if local_forgeries else None
        local_med_forgery = float(np.median(local_forgeries)) if local_forgeries else None
        local_max_forgery = float(np.max(local_forgeries)) if local_forgeries else None
        local_med_peak = float(np.median(local_peaks)) if local_peaks else None
        local_max_peak = float(np.mean(sorted(local_peaks, reverse=True)[:min(k_top, len(local_peaks))])) if local_peaks else None
        local_mean_cov = float(np.mean(sorted(local_coverages, reverse=True)[:min(k_top, len(local_coverages))])) if local_coverages else None
        local_max_cov = float(np.max(local_coverages)) if local_coverages else None
        local_suspicious_count = sum(1 for p in local_peaks if p >= settings.LOCAL_FORENSIC_HIGH_EVIDENCE_THRESHOLD)
        local_suspicious_pct = round((local_suspicious_count / max(1, analyzed_count)) * 100.0, 2)

        # 4. Subject Tracking across Frames
        subject_tracks = self.track_subjects_across_frames(
            frames=valid_frames,
            total_sampled_frames=analyzed_count
        )

        # 4.5 Object-Level Manipulation Findings
        manipulated_objects = self.build_manipulated_objects(
            frames=valid_frames,
            subject_tracks=subject_tracks
        )

        # 5. Temporal Consistency & Anomaly Behavior
        consistency, behavior = self._evaluate_temporal_consistency(valid_frames)

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        logger.info(
            f"Video temporal analysis completed in {elapsed_ms:.2f}ms: "
            f"{analyzed_count}/{total_sampled} frames analyzed ({failed_count} failed), "
            f"consistency={consistency}, behavior={behavior}, tracks={len(subject_tracks)}, "
            f"manipulated_objects={len(manipulated_objects)}."
        )

        return TemporalForensicResult(
            available=True,
            status="SUCCESS" if analyzed_count >= settings.VIDEO_MIN_FRAMES_FOR_ANALYSIS else "INSUFFICIENT_FRAMES",
            total_sampled_frames=total_sampled,
            analyzed_frames=analyzed_count,
            failed_frames=failed_count,
            sampling_rate_fps=settings.VIDEO_FORENSIC_SAMPLE_FPS,
            global_temporal_mean=round(global_mean, 4) if global_mean is not None else None,
            global_temporal_median=round(global_median, 4) if global_median is not None else None,
            global_temporal_max=round(global_max, 4) if global_max is not None else None,
            global_temporal_min=round(global_min, 4) if global_min is not None else None,
            global_suspicious_frame_count=global_suspicious_count,
            global_suspicious_frame_pct=global_suspicious_pct,
            local_temporal_mean_forgery_score=round(local_mean_forgery, 4) if local_mean_forgery is not None else None,
            local_temporal_median_forgery_score=round(local_med_forgery, 4) if local_med_forgery is not None else None,
            local_temporal_max_forgery_score=round(local_max_forgery, 4) if local_max_forgery is not None else None,
            local_temporal_mean_integrity=round(local_mean_forgery, 4) if local_mean_forgery is not None else None,
            local_temporal_median_integrity=round(local_med_forgery, 4) if local_med_forgery is not None else None,
            local_temporal_max_integrity=round(local_max_forgery, 4) if local_max_forgery is not None else None,
            local_median_peak_evidence=round(local_med_peak, 4) if local_med_peak is not None else None,
            local_max_peak_evidence=round(local_max_peak, 4) if local_max_peak is not None else None,
            local_mean_pixel_coverage_pct=round(local_mean_cov, 2) if local_mean_cov is not None else None,
            local_max_pixel_coverage_pct=round(local_max_cov, 2) if local_max_cov is not None else None,
            local_suspicious_frame_count=local_suspicious_count,
            local_suspicious_frame_pct=local_suspicious_pct,
            temporal_consistency=consistency,
            anomaly_behavior=behavior,
            timeline=timeline_points,
            subject_tracks=subject_tracks,
            manipulated_objects=manipulated_objects,
            frames=frame_records,
            representative_frame_urls=representative_urls,
            processing_time_ms=round(elapsed_ms, 2),
            notes=[
                f"Sampled {analyzed_count} frames at ~{settings.VIDEO_FORENSIC_SAMPLE_FPS} FPS.",
                f"Temporal consistency: {consistency} | Anomaly behavior: {behavior}.",
                f"Tracked {len(subject_tracks)} unique subject(s) across duration.",
                "Temporal aggregation improves evidence continuity but does not by itself constitute absolute calibration."
            ],
            details={
                "max_frames_cap": settings.VIDEO_FORENSIC_MAX_FRAMES,
                "min_frames_threshold": settings.VIDEO_MIN_FRAMES_FOR_ANALYSIS,
                "suspicious_frame_ratio_threshold": settings.TEMPORAL_SUSPICIOUS_FRAME_RATIO,
                "gend_score": round(float(np.mean(sorted(gend_scores, reverse=True)[:min(3, len(gend_scores))])), 4) if gend_scores else None,
                "sampled_frames": sampled_frames_list
            }
        )

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": "Temporal Video Forensic Analyzer",
            "ready": True,
            "status": "OPERATIONAL",
            "sample_fps": settings.VIDEO_FORENSIC_SAMPLE_FPS,
            "max_frames_cap": settings.VIDEO_FORENSIC_MAX_FRAMES
        }
