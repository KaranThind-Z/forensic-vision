import os
import uuid
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from app.core.config import settings
from app.core.logging_config import logger
from app.models.local_forensics import LocalForensicDetector
from app.schemas.analysis import (
    DetectionItem,
    FaceItem,
    SuspiciousRegion,
    SubjectForensicAssociation,
    LocalForensicArtifacts,
    LocalForensicResult
)


class LocalForensicAnalyzer:
    """
    Coordinates local manipulation detection, continuous anomaly mapping,
    artifact rendering, suspicious region extraction, and subject-level overlap association.
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(LocalForensicAnalyzer, cls).__new__(cls)
            cls._instance._detector = LocalForensicDetector()
        return cls._instance

    def __init__(self):
        if not hasattr(self, "_detector") or self._detector is None:
            self._detector = LocalForensicDetector()

    def analyze_local_forensics(
        self,
        image_bgr: np.ndarray,
        detections: Optional[List[DetectionItem]] = None,
        faces: Optional[List[FaceItem]] = None,
        analysis_id: Optional[str] = None,
        compression_tier: Optional[str] = None,
        estimated_q: Optional[int] = None
    ) -> LocalForensicResult:
        """
        Executes TruFor local manipulation analysis on the full uncropped image,
        renders visualization artifacts, extracts suspicious regions, and associates anomalies with subjects.
        """
        t0 = time.perf_counter()
        analysis_id = analysis_id or uuid.uuid4().hex[:12]
        detections = detections or []
        faces = faces or []

        if image_bgr is None or image_bgr.size == 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return LocalForensicResult(
                available=False,
                status="NOT_PERFORMED",
                model_name=settings.LOCAL_FORENSIC_MODEL_NAME,
                model_version="CVPR2023",
                scope="LOCAL_MANIPULATION_LOCALIZATION",
                processing_time_ms=round(elapsed_ms, 2),
                notes=["Local forensics skipped: No image data provided."]
            )

        # 1. Execute raw model inference
        raw_result = self._detector.run_raw_inference(
            image_bgr,
            compression_tier=compression_tier,
            estimated_q=estimated_q
        )

        if not raw_result.get("success", False):
            elapsed_ms = (time.perf_counter() - t0) * 1000
            status = raw_result.get("status", "ERROR")
            err_msg = raw_result.get("error", "Unknown error during local forensics")
            
            notes = [
                f"Local manipulation analysis could not be completed: {err_msg}",
                "The system operated with error isolation to preserve global and subject analyses."
            ]
            if status == "MODEL_UNAVAILABLE":
                notes.insert(0, f"Forensic localization model [{settings.LOCAL_FORENSIC_MODEL_NAME}] is not installed or checkpoint is missing.")

            return LocalForensicResult(
                available=False,
                status=status,
                model_name=settings.LOCAL_FORENSIC_MODEL_NAME,
                model_version="CVPR2023",
                scope="LOCAL_MANIPULATION_LOCALIZATION",
                processing_time_ms=round(elapsed_ms, 2),
                notes=notes,
                details={"error": err_msg}
            )

        # 2. Extract continuous maps
        loc_map: np.ndarray = raw_result["localization_map"]    # float32 [H, W], values in [0, 1]
        conf_map: np.ndarray = raw_result["reliability_map"]    # float32 [H, W], values in [0, 1]
        forgery_detection_score: Optional[float] = raw_result.get("forgery_detection_score", raw_result.get("integrity_score"))

        orig_h, orig_w = image_bgr.shape[:2]

        # Calculate whole-image continuous stats
        mean_manip_score = float(np.mean(loc_map))
        max_manip_score = float(np.max(loc_map))
        mean_reliability = float(np.mean(conf_map))

        if mean_reliability >= 0.65:
            reliability_tier = "HIGH"
        elif mean_reliability >= 0.45:
            reliability_tier = "MEDIUM"
        else:
            reliability_tier = "LOW"

        # 3. Generate Visual Artifacts
        artifacts_dir = settings.RESULTS_DIR / "forensic" / analysis_id
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        artifacts = self._render_and_save_artifacts(
            image_bgr=image_bgr,
            loc_map=loc_map,
            conf_map=conf_map,
            output_dir=artifacts_dir,
            analysis_id=analysis_id
        )

        # 4. Extract Suspicious Regions via Connected Components
        suspicious_regions, binary_mask = self._extract_suspicious_regions(
            loc_map=loc_map,
            threshold=settings.LOCAL_FORENSIC_ANOMALY_THRESHOLD,
            min_area=settings.LOCAL_FORENSIC_MIN_REGION_AREA
        )

        # 5. Compute Subject-Level Overlap Associations
        subject_associations = self._associate_subjects_with_anomalies(
            binary_mask=binary_mask,
            loc_map=loc_map,
            detections=detections,
            orig_shape=(orig_h, orig_w)
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000

        notes = [
            f"Evaluated pixel-level manipulation evidence using {settings.LOCAL_FORENSIC_MODEL_NAME}.",
            f"Extracted {len(suspicious_regions)} suspicious forensic region(s).",
            f"Mean manipulation evidence: {mean_manip_score:.4f}, Peak: {max_manip_score:.4f}, Reliability: {reliability_tier} ({mean_reliability:.4f})."
        ]

        logger.info(
            f"Local Forensics completed in {elapsed_ms:.2f}ms: "
            f"ForgeryScore={forgery_detection_score}, Regions={len(suspicious_regions)}, Overlaps={len(subject_associations)}."
        )

        return LocalForensicResult(
            available=True,
            status="SUCCESS",
            model_name=settings.LOCAL_FORENSIC_MODEL_NAME,
            model_version="CVPR2023",
            forgery_detection_score=forgery_detection_score,
            integrity_score=forgery_detection_score,
            mean_manipulation_score=round(mean_manip_score, 4),
            max_manipulation_score=round(max_manip_score, 4),
            reliability_score=round(mean_reliability, 4),
            reliability_tier=reliability_tier,
            suspicious_regions=suspicious_regions,
            subject_associations=subject_associations,
            artifacts=artifacts,
            scope="LOCAL_MANIPULATION_LOCALIZATION",
            processing_time_ms=round(elapsed_ms, 2),
            notes=notes,
            details={
                "anomaly_threshold": settings.LOCAL_FORENSIC_ANOMALY_THRESHOLD,
                "min_region_area": settings.LOCAL_FORENSIC_MIN_REGION_AREA,
                "original_dimensions": [orig_w, orig_h],
                "artifacts_saved": bool(artifacts is not None)
            }
        )

    def _render_and_save_artifacts(
        self,
        image_bgr: np.ndarray,
        loc_map: np.ndarray,
        conf_map: np.ndarray,
        output_dir: Path,
        analysis_id: str
    ) -> LocalForensicArtifacts:
        """
        Renders heatmap, alpha overlay, binary mask, and reliability map to disk.
        Ensures spatial alignment to prevent OpenCV size mismatch errors.
        Saves artifacts to both output_dir and backend/monitoring/results/.
        Returns LocalForensicArtifacts with static HTTP serving URLs.
        """
        try:
            # 0. Normalize image to 3-channel uint8
            if image_bgr.ndim == 2:
                base_img = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
            elif image_bgr.shape[2] == 4:
                base_img = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
            else:
                base_img = image_bgr.copy()

            if base_img.dtype != np.uint8:
                base_img = np.clip(base_img, 0, 255).astype(np.uint8)

            target_h, target_w = base_img.shape[:2]

            # Ensure spatial alignment between continuous maps and base image
            if (loc_map.shape[0], loc_map.shape[1]) != (target_h, target_w):
                loc_map_aligned = cv2.resize(loc_map, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            else:
                loc_map_aligned = loc_map

            if (conf_map.shape[0], conf_map.shape[1]) != (target_h, target_w):
                conf_map_aligned = cv2.resize(conf_map, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            else:
                conf_map_aligned = conf_map

            # 1. Continuous Localization Heatmap (Turbo Colormap)
            loc_uint8 = np.clip(loc_map_aligned * 255.0, 0, 255).astype(np.uint8)
            heatmap_bgr = cv2.applyColorMap(loc_uint8, cv2.COLORMAP_TURBO)
            output_dir.mkdir(parents=True, exist_ok=True)
            heatmap_path = output_dir / "heatmap.png"
            cv2.imwrite(str(heatmap_path), heatmap_bgr)

            # 2. Alpha-Blended Overlay (Original Image + Heatmap)
            overlay_bgr = cv2.addWeighted(base_img, 0.55, heatmap_bgr, 0.45, 0)
            overlay_path = output_dir / "overlay.png"
            cv2.imwrite(str(overlay_path), overlay_bgr)

            # 3. Thresholded Binary Anomaly Mask
            threshold_val = int(settings.LOCAL_FORENSIC_ANOMALY_THRESHOLD * 255)
            _, mask_binary = cv2.threshold(loc_uint8, threshold_val, 255, cv2.THRESH_BINARY)
            mask_path = output_dir / "mask.png"
            cv2.imwrite(str(mask_path), mask_binary)

            # 4. Reliability Map (Viridis Colormap)
            conf_uint8 = np.clip(conf_map_aligned * 255.0, 0, 255).astype(np.uint8)
            reliability_bgr = cv2.applyColorMap(conf_uint8, cv2.COLORMAP_VIRIDIS)
            reliability_path = output_dir / "reliability.png"
            cv2.imwrite(str(reliability_path), reliability_bgr)

            # 5. Mirror to backend/monitoring/results/ as required by monitoring pipeline
            try:
                mon_results_dir = settings.BASE_DIR / "backend" / "monitoring" / "results"
                mon_analysis_dir = mon_results_dir / analysis_id
                mon_analysis_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(mon_analysis_dir / "heatmap.png"), heatmap_bgr)
                cv2.imwrite(str(mon_analysis_dir / "overlay.png"), overlay_bgr)
                cv2.imwrite(str(mon_analysis_dir / "mask.png"), mask_binary)
                cv2.imwrite(str(mon_analysis_dir / "reliability.png"), reliability_bgr)
                # Also save canonical top-level heatmap in monitoring/results/
                cv2.imwrite(str(mon_results_dir / "heatmap.png"), heatmap_bgr)
                cv2.imwrite(str(mon_results_dir / f"{analysis_id}_heatmap.png"), heatmap_bgr)
            except Exception as mon_err:
                logger.warning(f"Could not mirror forensic artifacts to backend/monitoring/results: {mon_err}")

            return LocalForensicArtifacts(
                heatmap_url=f"/api/results/forensic/{analysis_id}/heatmap.png",
                overlay_url=f"/api/results/forensic/{analysis_id}/overlay.png",
                mask_url=f"/api/results/forensic/{analysis_id}/mask.png",
                reliability_url=f"/api/results/forensic/{analysis_id}/reliability.png"
            )
        except Exception as e:
            logger.error(f"Failed to render forensic artifacts: {e}", exc_info=True)
            return LocalForensicArtifacts()

    def _extract_suspicious_regions(
        self,
        loc_map: np.ndarray,
        threshold: float,
        min_area: int
    ) -> Tuple[List[SuspiciousRegion], np.ndarray]:
        """
        Extracts contiguous anomaly regions from continuous localization map.
        Returns: (List[SuspiciousRegion], binary_mask)
        """
        binary_mask = (loc_map >= threshold).astype(np.uint8)

        # Morphological opening to clean small isolated speckles
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)

        # Find connected contours
        contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        suspicious_regions: List[SuspiciousRegion] = []
        region_counter = 1

        for cnt in contours:
            area = int(cv2.contourArea(cnt))
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            
            # Extract statistics within bounding contour
            contour_mask = np.zeros_like(binary_mask)
            cv2.drawContours(contour_mask, [cnt], -1, 1, -1)
            
            region_scores = loc_map[contour_mask == 1]
            if len(region_scores) == 0:
                continue

            mean_score = float(np.mean(region_scores))
            peak_score = float(np.max(region_scores))

            if peak_score >= settings.LOCAL_FORENSIC_HIGH_EVIDENCE_THRESHOLD:
                evidence_level = "HIGH"
            elif peak_score >= 0.50:
                evidence_level = "MODERATE"
            else:
                evidence_level = "LOW"

            suspicious_regions.append(
                SuspiciousRegion(
                    region_id=region_counter,
                    bbox=[int(x), int(y), int(w), int(h)],
                    area_pixels=area,
                    mean_manipulation_score=round(mean_score, 4),
                    peak_manipulation_score=round(peak_score, 4),
                    evidence_level=evidence_level,
                    notes=f"Contiguous anomaly component with peak evidence {peak_score:.2f}."
                )
            )
            region_counter += 1

        # Priority 2: If peak score > 0.50 but no regions passed filtering, populate with highest-scoring region
        max_peak = float(np.max(loc_map))
        if len(suspicious_regions) == 0 and max_peak > 0.50:
            # 1. Try raw binary mask before opening
            raw_contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid_raw = [(c, int(cv2.contourArea(c))) for c in raw_contours if cv2.contourArea(c) > 0]
            valid_raw.sort(key=lambda x: x[1], reverse=True)
            for cnt, area in valid_raw[:3]:
                x, y, w, h = cv2.boundingRect(cnt)
                c_mask = np.zeros_like(binary_mask)
                cv2.drawContours(c_mask, [cnt], -1, 1, -1)
                scores = loc_map[c_mask == 1]
                if len(scores) > 0 and float(np.max(scores)) > 0.50:
                    pk = float(np.max(scores))
                    ev = "HIGH" if pk >= settings.LOCAL_FORENSIC_HIGH_EVIDENCE_THRESHOLD else "MODERATE"
                    suspicious_regions.append(
                        SuspiciousRegion(
                            region_id=region_counter,
                            bbox=[int(x), int(y), int(w), int(h)],
                            area_pixels=max(1, area),
                            mean_manipulation_score=round(float(np.mean(scores)), 4),
                            peak_manipulation_score=round(pk, 4),
                            evidence_level=ev,
                            notes=f"Focal anomaly component with peak evidence {pk:.2f}."
                        )
                    )
                    region_counter += 1
                    cleaned_mask[c_mask == 1] = 1

            # 2. If still empty, construct region around peak pixel
            if len(suspicious_regions) == 0:
                py, px = np.unravel_index(np.argmax(loc_map), loc_map.shape)
                h_map, w_map = loc_map.shape[:2]
                peak_mask = (loc_map >= 0.50).astype(np.uint8)
                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(peak_mask)
                peak_label = labels[py, px]
                if peak_label > 0:
                    stat = stats[peak_label]
                    rx = int(stat[cv2.CC_STAT_LEFT])
                    ry = int(stat[cv2.CC_STAT_TOP])
                    rw = int(stat[cv2.CC_STAT_WIDTH])
                    rh = int(stat[cv2.CC_STAT_HEIGHT])
                    c_scores = loc_map[labels == peak_label]
                    cleaned_mask[labels == peak_label] = 1
                else:
                    rw, rh = min(30, w_map), min(30, h_map)
                    rx, ry = max(0, min(w_map - rw, px - rw // 2)), max(0, min(h_map - rh, py - rh // 2))
                    c_scores = loc_map[ry:ry+rh, rx:rx+rw]
                    cleaned_mask[ry:ry+rh, rx:rx+rw] = 1
                pk = float(np.max(c_scores)) if len(c_scores) > 0 else max_peak
                mn = float(np.mean(c_scores)) if len(c_scores) > 0 else max_peak
                ev = "HIGH" if pk >= settings.LOCAL_FORENSIC_HIGH_EVIDENCE_THRESHOLD else "MODERATE"
                suspicious_regions.append(
                    SuspiciousRegion(
                        region_id=1,
                        bbox=[int(rx), int(ry), int(rw), int(rh)],
                        area_pixels=max(1, rw * rh),
                        mean_manipulation_score=round(mn, 4),
                        peak_manipulation_score=round(pk, 4),
                        evidence_level=ev,
                        notes=f"Peak localized anomaly region extracted around highest-scoring evidence ({pk:.2f})."
                    )
                )

        # Sort suspicious regions by peak manipulation score descending
        suspicious_regions.sort(key=lambda r: r.peak_manipulation_score, reverse=True)
        return suspicious_regions, cleaned_mask

    def _associate_subjects_with_anomalies(
        self,
        binary_mask: np.ndarray,
        loc_map: np.ndarray,
        detections: List[DetectionItem],
        orig_shape: Tuple[int, int]
    ) -> List[SubjectForensicAssociation]:
        """
        Computes spatial overlap between detected subjects and the forensic anomaly mask.
        Uses cautious scientific phrasing ('Forensic anomaly overlaps this detected subject').
        """
        associations: List[SubjectForensicAssociation] = []
        orig_h, orig_w = orig_shape

        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            # Clamp to image boundaries
            x1 = max(0, min(x1, orig_w - 1))
            y1 = max(0, min(y1, orig_h - 1))
            x2 = max(x1 + 1, min(x2, orig_w))
            y2 = max(y1 + 1, min(y2, orig_h))

            box_area = (x2 - x1) * (y2 - y1)
            if box_area <= 0:
                continue

            # Calculate overlap with thresholded binary mask
            sub_mask = binary_mask[y1:y2, x1:x2]
            overlap_pixels = int(np.count_nonzero(sub_mask))
            overlap_pct = (overlap_pixels / box_area) * 100.0

            # Determine local evidence level
            if overlap_pct >= (settings.LOCAL_FORENSIC_OVERLAP_HIGH_THRESHOLD * 100.0):
                evidence_level = "HIGH"
            elif overlap_pct >= 15.0:
                evidence_level = "MODERATE"
            elif overlap_pct > 0.0:
                evidence_level = "LOW"
            else:
                evidence_level = "NONE"

            interpretation = (
                f"Forensic anomaly overlaps this detected {det.category} ({det.class_name} #{det.id}) "
                f"by {overlap_pct:.1f}% ({overlap_pixels} pixels)."
            )

            associations.append(
                SubjectForensicAssociation(
                    subject_id=det.id,
                    category=det.category,
                    class_name=det.class_name,
                    overlap_percentage=round(overlap_pct, 2),
                    overlap_area_pixels=overlap_pixels,
                    local_evidence_level=evidence_level,
                    interpretation=interpretation
                )
            )

        return associations
