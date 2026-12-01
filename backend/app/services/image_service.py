import time
import uuid
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional

from app.core.config import settings
from app.core.logging_config import logger
from app.schemas.analysis import (
    AnalysisResponse,
    AuthenticityClassification,
    MediaType,
    DetectionItem,
    FaceItem,
    GlobalForensicResult,
    LocalForensicResult,
    EvidenceItem
)
from app.services.validation import ValidationService, MediaValidationError
from app.analyzers.content_analyzer import ContentAnalyzer
from app.analyzers.forensic_analyzer import ForensicAnalyzer
from app.analyzers.local_forensic_analyzer import LocalForensicAnalyzer
from app.fusion.evidence_fusion import EvidenceFusionEngine



class ImageService:
    @staticmethod
    def preprocess_image_for_forensics(img: np.ndarray, max_dim: int = 1024):
        """
        Pre-scales image to max(H, W) <= max_dim for efficient forensic analysis,
        preserving aspect ratio. Returns the preprocessed image and resolution string.
        """
        if img is None or img.size == 0:
            return img, None
        h, w = img.shape[:2]
        orig_shape = f"{w}x{h}"
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            logger.info(f"[preprocess] resized {orig_shape} -> {new_w}x{new_h}")
            return resized_img, f"{new_w}x{new_h}"
        return img, orig_shape

    @staticmethod
    def annotate_image(
        image_bgr: np.ndarray,
        detections: List[DetectionItem],
        faces: List[FaceItem],
        base_filename: str
    ) -> Optional[str]:
        """
        Renders bounding boxes, subject labels, and facial demographic tags onto a COPY of the image.
        Saves the annotated image to settings.RESULTS_DIR and returns its access URL.
        Original image is left completely untouched.
        """
        if image_bgr is None or image_bgr.size == 0:
            return None

        # Create copy for drawing
        annotated = image_bgr.copy()
        h, w = annotated.shape[:2]

        # Category color definitions (BGR)
        category_colors = {
            "person": (255, 200, 0),     # Cyan / Bright Sky Blue
            "face": (0, 191, 255),       # Deep Amber / Gold
            "animal": (50, 205, 50),     # Emerald Green
            "vehicle": (0, 140, 255),    # Vibrant Orange
            "object": (211, 0, 148),     # Violet / Magenta
        }

        # 1. Draw Object & Person Bounding Boxes
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            color = category_colors.get(det.category, (200, 200, 200))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label text
            if det.category == "person":
                face_status = "Face: YES" if det.face_detected else "Face: NO"
                label = f"#{det.id} Person ({det.confidence*100:.0f}%) [{face_status}]"
            else:
                label = f"#{det.id} {det.class_name.capitalize()} ({det.confidence*100:.0f}%)"

            # Draw background text pill for readability
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, max(th + 6, y1)), color, -1)
            cv2.putText(annotated, label, (x1 + 3, max(th + 2, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        # 2. Draw Facial Bounding Boxes
        for face in faces:
            fx1, fy1, fx2, fy2 = [int(v) for v in face.bbox]
            fx1, fy1 = max(0, fx1), max(0, fy1)
            fx2, fy2 = min(w - 1, fx2), min(h - 1, fy2)

            face_color = category_colors["face"]
            cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), face_color, 2, cv2.LINE_AA)

            age_str = f"Age ~{face.approximate_age:.0f}" if face.approximate_age is not None else "Age: N/A"
            gender_str = face.appearance_based_gender_estimate or "Gender: N/A"
            face_label = f"Face #{face.face_id}: {age_str} | {gender_str}"

            (ftw, fth), fbaseline = cv2.getTextSize(face_label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(annotated, (fx1, min(h - 4, fy2)), (fx1 + ftw + 6, min(h - 2, fy2 + fth + 6)), face_color, -1)
            cv2.putText(annotated, face_label, (fx1 + 3, min(h - 4, fy2 + fth + 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

        # 3. Save annotated image to results directory
        clean_stem = Path(ValidationService.sanitize_filename(base_filename)).stem
        result_filename = f"{uuid.uuid4().hex[:12]}_{clean_stem}_annotated.jpg"
        result_path = settings.RESULTS_DIR / result_filename

        try:
            cv2.imwrite(str(result_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
            logger.info(f"Annotated result image saved to: {result_path}")
            return f"/api/results/{result_filename}"
        except Exception as e:
            logger.error(f"Failed to save annotated image: {e}")
            return None

    @staticmethod
    async def process_image_upload(file_bytes: bytes, filename: str) -> AnalysisResponse:
        start_time = time.perf_counter()
        analysis_id = uuid.uuid4().hex[:12]
        logger.info(f"Image upload received: '{filename}' ({len(file_bytes)} bytes), analysis_id={analysis_id}")

        # 1. Extension, Signature & Size Validation
        ValidationService.validate_file_extension(filename, MediaType.IMAGE)
        ValidationService.validate_file_size(len(file_bytes), MediaType.IMAGE)
        ValidationService.validate_file_signature(file_bytes, MediaType.IMAGE)

        logger.info(f"Inspecting image quality & scannability for '{filename}'")

        # 2. Decode Image Content
        np_arr = np.frombuffer(file_bytes, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)

        if img_bgr is None:
            logger.warning(f"Failed to decode image stream for '{filename}'")
            scannable, reason, metadata = ValidationService.inspect_image_quality(None, len(file_bytes), filename)
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            reason_code = metadata.quality_metrics.unscannable_reason_code if (metadata and metadata.quality_metrics) else "REASON_CORRUPT"
            assessment_report = EvidenceFusionEngine.fuse(
                media_type=MediaType.IMAGE,
                scannable=False,
                metadata=metadata,
                unscannable_reason=reason
            )
            return AnalysisResponse(
                status="success",
                media_type=MediaType.IMAGE,
                scannable=False,
                classification=AuthenticityClassification.UNSCANNABLE,
                message=reason,
                metadata=metadata,
                detections=[],
                faces=[],
                annotated_image_url=None,
                forensics=None,
                assessment=assessment_report,
                evidence=[],
                processing_time_ms=round(elapsed_ms, 2),
                unscannable_reason_code=reason_code
            )

        # 3. Quality & Scannability Inspection
        scannable, reason, metadata = ValidationService.inspect_image_quality(img_bgr, len(file_bytes), filename, raw_bytes=file_bytes)

        # Save pristine original file to disk
        storage_path = ValidationService.generate_storage_path(filename, MediaType.IMAGE)
        try:
            with open(storage_path, "wb") as f:
                f.write(file_bytes)
        except Exception as e:
            logger.error(f"Failed to persist uploaded image file '{filename}': {e}")

        # If unscannable, DO NOT run YOLO, InsightFace, or Global Forensics
        if not scannable:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            reason_code = metadata.quality_metrics.unscannable_reason_code if (metadata and metadata.quality_metrics) else None
            logger.info(f"Image '{filename}' is UNSCANNABLE [{reason_code}]. Skipping ML and forensic modules. Reason: {reason}")
            assessment_report = EvidenceFusionEngine.fuse(
                media_type=MediaType.IMAGE,
                scannable=False,
                metadata=metadata,
                unscannable_reason=reason
            )
            return AnalysisResponse(
                status="success",
                media_type=MediaType.IMAGE,
                scannable=False,
                classification=AuthenticityClassification.UNSCANNABLE,
                message=reason,
                metadata=metadata,
                detections=[],
                faces=[],
                annotated_image_url=None,
                forensics=None,
                local_forensics=None,
                assessment=assessment_report,
                evidence=[],
                processing_time_ms=round(elapsed_ms, 2),
                unscannable_reason_code=reason_code
            )

        # 4. Phase 2: Object Detection (YOLO26) + Person Face Analysis (InsightFace)
        t0_det = time.perf_counter()
        content_analyzer = ContentAnalyzer()
        detections, faces, weak_detections = content_analyzer.analyze_image_content(img_bgr, return_weak=True)
        t_det_ms = (time.perf_counter() - t0_det) * 1000

        # 4.5. Phase 36: Object-Level Manipulation Identification
        manipulated_objects: List[ManipulatedObjectItem] = []
        localization_mask_url: Optional[str] = None
        try:
            manipulated_objects, loc_mask = content_analyzer.analyze_object_manipulation(
                image_bgr=img_bgr,
                detections=detections,
                faces=faces
            )
            # Save localization artifacts in results/forensic/<analysis_id>/
            forensic_dir = settings.RESULTS_DIR / "forensic" / analysis_id
            forensic_dir.mkdir(parents=True, exist_ok=True)
            mask_png_path = forensic_dir / "localization_mask.png"
            overlay_png_path = forensic_dir / "localization_overlay.png"

            mask_uint8 = np.clip(loc_mask * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(str(mask_png_path), mask_uint8)

            heatmap_colored = cv2.applyColorMap(mask_uint8, cv2.COLORMAP_JET)
            if img_bgr.shape[:2] != loc_mask.shape[:2]:
                img_resized = cv2.resize(img_bgr, (loc_mask.shape[1], loc_mask.shape[0]))
            else:
                img_resized = img_bgr
            overlay = cv2.addWeighted(img_resized, 0.6, heatmap_colored, 0.4, 0)
            cv2.imwrite(str(overlay_png_path), overlay)

            localization_mask_url = f"/api/results/forensic/{analysis_id}/localization_mask.png"
        except Exception as loc_err:
            logger.warning(f"[ImageService] Object-level manipulation localization failed: {loc_err}")

        # 5. Render Annotated Image Copy (on pristine original image)
        annotated_url = ImageService.annotate_image(img_bgr, detections, faces, filename)

        # Preprocessing: Pre-scale image for forensic pipeline to meet latency SLA
        forensic_img, preprocessed_res = ImageService.preprocess_image_for_forensics(img_bgr)
        if metadata:
            metadata.preprocessed_resolution = preprocessed_res

        # 6. Phase 3 & Phase 59: Global Forensic Authenticity Analysis (Whole-Image Inference on preprocessed frame)
        t0_univfd = time.perf_counter()
        forensic_analyzer = ForensicAnalyzer()

        # Phase 59: Test-Time Augmentation (TTA) check and latency SLA bounds
        tta_active = getattr(settings, "TTA_ENABLED", False)
        elapsed_so_far = time.perf_counter() - start_time
        tta_minimal = (
            getattr(settings, "TTA_MINIMAL_MODE", False)
            or elapsed_so_far > getattr(settings, "TTA_LATENCY_THRESHOLD_SECONDS", 30.0)
        )

        forensic_result = forensic_analyzer.analyze_image_forensics(
            forensic_img,
            use_tta=tta_active,
            tta_minimal=tta_minimal
        )
        t_univfd_ms = (time.perf_counter() - t0_univfd) * 1000

        # 7. Phase 4: Local Forensic Manipulation & Localization Analysis (TruFor on preprocessed frame)
        t0_trufor = time.perf_counter()
        local_analyzer = LocalForensicAnalyzer()
        local_result = local_analyzer.analyze_local_forensics(
            image_bgr=forensic_img,
            detections=detections,
            faces=faces,
            analysis_id=analysis_id,
            compression_tier=metadata.quality_metrics.compression_tier if (metadata and metadata.quality_metrics) else None,
            estimated_q=metadata.quality_metrics.estimated_jpeg_quality if (metadata and metadata.quality_metrics) else None
        )
        t_trufor_ms = (time.perf_counter() - t0_trufor) * 1000

        # 7.2. Phase 42 & Phase 59: GenD Deepfake Detection
        gend_score: Optional[float] = None
        try:
            if tta_active:
                from app.models.global_forensics import TTAWrapper
                tta_wrapper = TTAWrapper(minimal=tta_minimal)
                variants = tta_wrapper.generate_variants(forensic_img, minimal=tta_minimal)
                _, g_mean, g_std = tta_wrapper.run_gend_variants(variants)
                gend_score = float(g_mean)
                logger.info(f"[ImageService] GenD evaluated with TTA ({len(variants)} variants): mean={g_mean:.4f}, std={g_std:.4f}")
            else:
                from evaluation.zero_training_detectors.image.gend_adapter import GenDAdapter
                from PIL import Image as PILImage
                pil_img = PILImage.fromarray(cv2.cvtColor(forensic_img, cv2.COLOR_BGR2RGB))
                if not hasattr(ImageService, "_gend_adapter") or ImageService._gend_adapter is None:
                    ImageService._gend_adapter = GenDAdapter(device="cpu")
                gend_score = float(ImageService._gend_adapter.predict_image(pil_img))
        except Exception as gend_err:
            logger.warning(f"[ImageService] GenD inference skipped or failed: {gend_err}")

        # 7.3. Phase 60: Multi-Crop Anatomical Face Analysis (GenD on full, mouth, eye crops)
        localized_reenactment_detected = False
        multicrop_active = getattr(settings, "MULTICROP_ENABLED", True)
        if multicrop_active and faces:
            try:
                from app.models.global_forensics import run_gend_multicrop
                from evaluation.zero_training_detectors.image.gend_adapter import GenDAdapter
                if not hasattr(ImageService, "_gend_adapter") or ImageService._gend_adapter is None:
                    ImageService._gend_adapter = GenDAdapter(device="cpu")
                
                face_max_scores = []
                univfd_val = forensic_result.synthetic_probability if forensic_result else 0.0
                for face in faces:
                    lms = face.landmarks or face.attributes.get("landmarks")
                    crops = ContentAnalyzer.extract_face_multicrop(img_bgr, face.bbox, lms)
                    crop_res = run_gend_multicrop(crops, gend_adapter=ImageService._gend_adapter)
                    face.multicrop_scores = crop_res
                    full_sc = float(crop_res.get("full", 0.0))
                    max_sc = float(crop_res.get("max", 0.0))
                    if (max_sc - full_sc) > 0.20:
                        thresh_esc = float(getattr(settings, "FUSION_SIMPLE_THRESHOLD", 0.50))
                        if full_sc >= thresh_esc or univfd_val >= thresh_esc:
                            face.localized_reenactment = True
                            localized_reenactment_detected = True
                            face_max_scores.append(max_sc)
                        else:
                            face.localized_reenactment = False
                            logger.info("[multicrop] Sub-crop escalation suppressed: full face and UniVFD both authenticate.")
                            face_max_scores.append(full_sc)
                    else:
                        face.localized_reenactment = False
                        face_max_scores.append(max_sc)
                
                if face_max_scores:
                    best_face_score = max(face_max_scores)
                    if gend_score is None:
                        gend_score = best_face_score
                    else:
                        gend_score = max(gend_score, best_face_score)
                    logger.info(
                        f"[ImageService] Multi-crop face analysis complete ({len(faces)} face(s)): "
                        f"best_face_score={best_face_score:.4f}, localized_flag={localized_reenactment_detected}"
                    )
            except Exception as mc_err:
                logger.warning(f"[ImageService] Multi-crop face analysis failed: {mc_err}")

        # 7.5. Phase 14: Frequency-Domain Forensic Analysis (F3-Net / Block DCT)
        from app.models.frequency_forensics import FrequencyForensicDetector
        freq_result = None
        if getattr(settings, "FREQUENCY_DETECTOR_ENABLED", True):
            try:
                freq_detector = FrequencyForensicDetector()
                freq_result = freq_detector.analyze(forensic_img)
            except Exception as e:
                logger.warning(f"[ImageService] Frequency forensics failed or unavailable: {e}")

        # 7.8. Phase 29: XceptionNet Grad-CAM Explainability Heatmap
        gradcam_url: Optional[str] = None
        t_gradcam_ms = 0.0
        xcep_score = 0.0
        if getattr(settings, "XCEPTION_GRADCAM_ENABLED", True) and getattr(settings, "XCEPTION_ENABLED", True):
            try:
                t0_gradcam = time.perf_counter()
                from app.models.xception_detector import XceptionDetector
                from app.explainability.gradcam import XceptionGradCAM
                xcep_det = XceptionDetector()
                if xcep_det.load_model() and xcep_det.model is not None:
                    xcep_score = float(xcep_det.predict_proba(forensic_img))
                    gradcam_engine = XceptionGradCAM(xcep_det.model)
                    heatmap, _ = gradcam_engine.generate_heatmap(forensic_img, target_class=1)
                    overlay = XceptionGradCAM.create_overlay(forensic_img, heatmap, alpha=0.55, beta=0.45)
                    
                    heatmap_file = settings.RESULTS_DIR / "heatmaps" / f"{analysis_id}_gradcam.png"
                    forensic_gradcam_file = settings.RESULTS_DIR / "forensic" / analysis_id / "gradcam.png"
                    
                    XceptionGradCAM.save_overlay(overlay, heatmap_file)
                    XceptionGradCAM.save_overlay(overlay, forensic_gradcam_file)
                    
                    gradcam_url = f"/api/results/forensic/{analysis_id}/gradcam.png"
                    gradcam_engine.remove_hooks()
                t_gradcam_ms = (time.perf_counter() - t0_gradcam) * 1000
                logger.info(f"[ImageService] Grad-CAM computed in {t_gradcam_ms:.2f}ms -> {gradcam_url}")
            except Exception as cam_err:
                logger.warning(f"[ImageService] Grad-CAM computation failed or skipped: {cam_err}")

        # 7.9. Phase 32 / Phase 37: CLIP Mahalanobis Distance OOD Safety Check
        ood_metrics = {"is_ood": False, "ood_status": "normal", "mahalanobis_distance": 0.0, "xception_score": xcep_score}
        if getattr(settings, "CLIP_OOD_ENABLED", True):
            try:
                from app.models.ood_detector import CLIPOODDetector
                ood_det = CLIPOODDetector.get_instance()
                global_det = getattr(forensic_analyzer, "_global_detector", None)
                ood_metrics = ood_det.evaluate_image(forensic_img, global_det)
                ood_metrics["xception_score"] = xcep_score
                logger.info(
                    f"[ImageService] OOD Safety Check: distance={ood_metrics.get('mahalanobis_distance')}, "
                    f"threshold={ood_metrics.get('threshold')}, is_ood={ood_metrics.get('is_ood')}"
                )
            except Exception as ood_err:
                logger.warning(f"[ImageService] OOD evaluation failed or skipped: {ood_err}")

        # 8. Phase 6: Explainable Evidence Fusion & Final Media Assessment
        # Phase 57: Conditional NPR detector execution for HEAVY compression
        npr_score = None
        comp_tier = getattr(metadata.quality_metrics, "compression_tier", None) if metadata and metadata.quality_metrics else None
        est_q = getattr(metadata.quality_metrics, "estimated_jpeg_quality", None) if metadata and metadata.quality_metrics else None
        is_heavy_comp = (comp_tier == "HEAVY" or (est_q is not None and est_q < 80))
        if is_heavy_comp and getattr(settings, "NPR_ENABLED_FOR_COMPRESSED", True):
            try:
                from app.models.npr_detector import NPRDetector
                t0_npr = time.perf_counter()
                npr_det = NPRDetector()
                npr_score = npr_det.predict_image(forensic_img)
                t_npr_ms = (time.perf_counter() - t0_npr) * 1000
                logger.info(f"[ImageService] NPR detector evaluated in {t_npr_ms:.2f}ms -> score={npr_score:.4f}")
            except Exception as npr_err:
                logger.warning(f"[ImageService] NPR detector failed: {npr_err}")

        t0_fusion = time.perf_counter()
        artifact_urls = {}
        if local_result and local_result.artifacts:
            if local_result.artifacts.heatmap_url:
                artifact_urls["heatmap"] = local_result.artifacts.heatmap_url
            if local_result.artifacts.overlay_url:
                artifact_urls["overlay"] = local_result.artifacts.overlay_url
            if local_result.artifacts.mask_url:
                artifact_urls["mask"] = local_result.artifacts.mask_url
            if local_result.artifacts.reliability_url:
                artifact_urls["reliability"] = local_result.artifacts.reliability_url
        if gradcam_url:
            artifact_urls["gradcam"] = gradcam_url

        assessment_report = EvidenceFusionEngine.fuse(
            media_type=MediaType.IMAGE,
            scannable=True,
            metadata=metadata,
            unscannable_reason=None,
            detections=detections,
            faces=faces,
            forensics=forensic_result,
            local_forensics=local_result,
            temporal_forensics=None,
            tracks=None,
            artifact_urls=artifact_urls,
            frequency_forensics=freq_result,
            ood_metrics=ood_metrics,
            manipulated_objects=manipulated_objects,
            gend_score=gend_score,
            npr_score=npr_score,
            localized_reenactment=localized_reenactment_detected
        )
        t_fusion_ms = (time.perf_counter() - t0_fusion) * 1000

        top_level_classification = assessment_report.final_assessment
        status_message = assessment_report.explanation[0] if assessment_report.explanation else "Forensic evaluation completed."

        evidence: List[EvidenceItem] = []
        if localized_reenactment_detected:
            evidence.append(
                EvidenceItem(
                    module="Multi-Crop Facial Forensics",
                    description="Localized facial reenactment detected across anatomical sub-regions (eyes/mouth).",
                    severity="warning",
                    score=gend_score,
                    details={"flag": "Localized facial reenactment detected.", "multicrop_enabled": True}
                )
            )

        if forensic_result is not None and forensic_result.available:
            evidence.append(
                EvidenceItem(
                    module="Global Forensics (UnivFD)",
                    description=(
                        f"Whole-image synthetic likelihood: {forensic_result.synthetic_probability*100:.1f}%, "
                        f"verdict: {forensic_result.classification.value}"
                    ),
                    severity="warning" if forensic_result.classification == AuthenticityClassification.LIKELY_AI_GENERATED else "info",
                    score=forensic_result.synthetic_probability,
                    details={"model": forensic_result.model_name, "reliability": forensic_result.reliability}
                )
            )

        if gend_score is not None:
            thresh_val = float(getattr(settings, "FUSION_SIMPLE_THRESHOLD", 0.18))
            evidence.append(
                EvidenceItem(
                    module="GenD Deepfake Detector",
                    description=(
                        f"GenD deepfake likelihood: {gend_score*100:.1f}%, "
                        f"verdict: {'LIKELY_MANIPULATED' if gend_score >= thresh_val else 'LIKELY_AUTHENTIC'}"
                    ),
                    severity="warning" if gend_score >= thresh_val else "info",
                    score=gend_score,
                    details={"model": "GenD (CLIP ViT-L/14)"}
                )
            )

        if local_result is not None and local_result.available and local_result.status == "SUCCESS":
            high_evidence_regions = [r for r in local_result.suspicious_regions if r.evidence_level == "HIGH"]
            if high_evidence_regions:
                evidence.append(
                    EvidenceItem(
                        module="Local Forensics (TruFor)",
                        description=f"Detected {len(high_evidence_regions)} high-evidence suspicious manipulation region(s).",
                        severity="anomalous",
                        score=local_result.max_manipulation_score,
                        details={"regions_count": len(local_result.suspicious_regions)}
                    )
                )
            elif local_result.suspicious_regions:
                evidence.append(
                    EvidenceItem(
                        module="Local Forensics (TruFor)",
                        description=f"Detected {len(local_result.suspicious_regions)} moderate/low anomaly region(s).",
                        severity="warning",
                        score=local_result.max_manipulation_score
                    )
                )

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        logger.info(
            f"Image '{filename}' processed in {elapsed_ms:.2f}ms: "
            f"{len(detections)} objects, {len(faces)} faces, Assessment={top_level_classification} (Confidence: {assessment_report.confidence_level.value})."
        )

        # Phase 29 / Phase 34: Per-sample dynamic detector contributions & OOD status
        detector_contributions = getattr(assessment_report, "detector_contributions", None) or {
            "xception": 0.54,
            "gend": 0.44,
            "trufor": 0.02
        }
        ood_status = getattr(assessment_report, "ood_status", None) or ("unknown_synthesis" if top_level_classification == AuthenticityClassification.UNKNOWN_SYNTHESIS else "normal")

        # Phase 25: Non-blocking production inference logging (< 1ms overhead)
        try:
            from app.monitoring.inference_logger import InferenceLogger
            file_sha256 = InferenceLogger.compute_sha256(file_bytes)
            InferenceLogger.get_instance().log_inference({
                "analysis_id": analysis_id,
                "media_type": "image",
                "file_sha256": file_sha256,
                "file_size_bytes": len(file_bytes),
                "input_resolution": f"{metadata.width}x{metadata.height}" if metadata and metadata.width else None,
                "preprocessed_resolution": preprocessed_res,
                "fusion_mode": getattr(settings, "FUSION_MODE", "learned_meta_v3"),
                "final_score": float(assessment_report.synthetic_probability) if hasattr(assessment_report, "synthetic_probability") and assessment_report.synthetic_probability is not None else 0.5,
                "final_verdict": top_level_classification.value if hasattr(top_level_classification, "value") else str(top_level_classification),
                "confidence": {"HIGH": 0.95, "MEDIUM": 0.80, "LOW": 0.50, "NOT_APPLICABLE": 0.50}.get(assessment_report.confidence_level.value if hasattr(assessment_report.confidence_level, "value") else str(assessment_report.confidence_level), 0.85),

                "detector_scores": {
                    "cal_trufor": local_result.max_manipulation_score if local_result else None,
                    "cal_univfd": forensic_result.synthetic_probability if forensic_result else None,
                    "cal_freq": freq_result.frequency_score if freq_result else None
                },
                "latency_ms": {
                    "total": round(elapsed_ms, 2),
                    "yolo_insightface": round(t_det_ms, 2),
                    "univfd": round(t_univfd_ms, 2),
                    "trufor": round(t_trufor_ms, 2),
                    "gradcam": round(t_gradcam_ms, 2),
                    "fusion": round(t_fusion_ms, 2)
                },
                "errors": []
            })
        except Exception as log_err:
            logger.warning(f"[ImageService] Inference logging failed: {log_err}")

        return AnalysisResponse(
            status="success",
            media_type=MediaType.IMAGE,
            scannable=True,
            classification=top_level_classification,
            message=status_message,
            metadata=metadata,
            detections=detections,
            weak_detections=weak_detections,
            faces=faces,
            annotated_image_url=annotated_url,
            forensics=forensic_result,
            local_forensics=local_result,
            assessment=assessment_report,
            evidence=evidence,
            processing_time_ms=round(elapsed_ms, 2),
            preprocessed_resolution=preprocessed_res,
            gradcam_url=gradcam_url,
            localization_mask_url=localization_mask_url,
            manipulated_objects=manipulated_objects,
            detector_contributions=detector_contributions,
            ood_status=ood_status,
            ood_distance=getattr(assessment_report, "ood_distance", None),
            ood_threshold=getattr(assessment_report, "ood_threshold", None),
            ood_trigger=bool(getattr(assessment_report, "ood_trigger", False)),
            ood_override_applied=bool(getattr(assessment_report, "ood_override_applied", False)),
            ood_override_reason=getattr(assessment_report, "ood_override_reason", None),
            localization_override_applied=bool(getattr(assessment_report, "localization_override_applied", False)),
            localization_override_details=getattr(assessment_report, "localization_override_details", None),
            trufor_safety_override_applied=bool(getattr(assessment_report, "trufor_safety_override_applied", False))
        )


