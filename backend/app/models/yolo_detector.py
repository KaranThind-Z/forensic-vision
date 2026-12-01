import time
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from app.core.config import settings
from app.core.logging_config import logger
from app.models.base import BaseDetector
from app.schemas.analysis import DetectionItem


class YoloDetector(BaseDetector):
    """
    Ultralytics YOLO detector adapter for general person, animal, vehicle, and object detection.
    Prepares for and uses pretrained YOLO26 / YOLOv8 checkpoints (e.g. yolo26n.pt / yolov8n.pt).
    """
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.model_path = Path(model_path or settings.YOLO_MODEL_PATH)
        self.configured_device = device or settings.DEVICE
        self.device = "cpu"
        self._model = None
        self._is_loaded = False
        self._load_error: Optional[str] = None
        self._ultralytics_version: Optional[str] = None

    def _resolve_model_path(self) -> Path:
        candidates = [
            self.model_path,
            Path(settings.BASE_DIR) / "models" / "yolo" / self.model_path.name,
            Path(__file__).resolve().parent.parent.parent.parent / "models" / "yolo" / self.model_path.name,
            Path(__file__).resolve().parent.parent.parent / "models" / "yolo" / self.model_path.name,
            Path("models/yolo") / self.model_path.name,
            Path("../models/yolo") / self.model_path.name,
            Path(self.model_path.name),
        ]
        for c in candidates:
            if c.exists():
                return c.resolve()
        return self.model_path

    def _determine_device(self) -> str:
        if self.configured_device.lower() == "cpu":
            return "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def load_model(self) -> bool:
        """
        Loads the YOLO checkpoint once and reuses the instance.
        """
        if self._is_loaded and self._model is not None:
            return True

        try:
            import ultralytics
            from ultralytics import YOLO
            self._ultralytics_version = getattr(ultralytics, "__version__", "unknown")

            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            self.device = self._determine_device()

            resolved_path = self._resolve_model_path()
            if resolved_path.exists():
                model_identifier = str(resolved_path)
            else:
                model_identifier = self.model_path.name

            logger.info(f"Loading YOLO detector [{model_identifier}] on device: [{self.device}]...")
            
            try:
                self._model = YOLO(model_identifier)
            except Exception as e:
                # Fallback to yolov8m.pt if yolo26m.pt is not in ultralytics assets or corrupted
                logger.warning(f"Failed to load '{model_identifier}': {e}. Falling back to 'yolov8m.pt'...")
                self._model = YOLO("yolov8m.pt")

            # Assign device
            if self.device == "cuda":
                try:
                    self._model.to("cuda")
                except Exception as e:
                    logger.warning(f"Could not move YOLO to CUDA: {e}. Falling back to CPU.")
                    self.device = "cpu"
                    self._model.to("cpu")
            else:
                self._model.to("cpu")

            self._is_loaded = True
            self._load_error = None
            logger.info(f"YOLO detector successfully initialized on {self.device} (Ultralytics v{self._ultralytics_version}).")
            return True
        except Exception as e:
            self._is_loaded = False
            self._load_error = str(e)
            logger.error(f"YOLO detector initialization failed: {e}")
            return False

    @staticmethod
    def _compute_box_iou(b1: List[float], b2: List[float]) -> float:
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
        area2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0.0

    def _extract_detections(
        self,
        results,
        conf_thresh: float,
        weak_thresh: float,
        start_det_idx: int = 1,
        start_weak_idx: int = 1
    ) -> Tuple[List[DetectionItem], List[DetectionItem]]:
        detections: List[DetectionItem] = []
        weak_detections: List[DetectionItem] = []
        det_idx = start_det_idx
        weak_idx = start_weak_idx

        for r in results:
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue

            for box in boxes:
                cls_id = int(box.cls[0].item())
                class_name = r.names.get(cls_id, f"class_{cls_id}").lower()
                confidence = float(box.conf[0].item())
                xyxy = box.xyxy[0].tolist()

                # Classify into high-level categories
                if class_name == "person":
                    category = "person"
                elif class_name in [
                    "dog", "cat", "bird", "horse", "sheep", "cow", "elephant",
                    "bear", "zebra", "giraffe"
                ]:
                    category = "animal"
                elif class_name in [
                    "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"
                ]:
                    category = "vehicle"
                else:
                    category = "object"

                x1, y1, x2, y2 = xyxy
                is_weak = (confidence < conf_thresh)

                item = DetectionItem(
                    id=det_idx,
                    class_name=class_name,
                    class_id=cls_id,
                    category=category,
                    confidence=round(confidence, 4),
                    bbox=[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    face_detected=None,
                    associated_face_id=None,
                    attributes={"raw_confidence": round(confidence, 4)},
                    is_weak_detection=is_weak
                )

                # Primary detection threshold (>= 0.15)
                if confidence >= conf_thresh:
                    detections.append(item)
                    det_idx += 1

                # Weak detection collection (0.10 <= conf < 0.15)
                if weak_thresh <= confidence < conf_thresh:
                    weak_item = DetectionItem(
                        id=weak_idx,
                        class_name=class_name,
                        class_id=cls_id,
                        category=category,
                        confidence=round(confidence, 4),
                        bbox=[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        face_detected=None,
                        associated_face_id=None,
                        attributes={"tier": "weak", "raw_confidence": round(confidence, 4)},
                        is_weak_detection=True
                    )
                    weak_detections.append(weak_item)
                    weak_idx += 1

        return detections, weak_detections

    def detect_with_weak(
        self,
        image_bgr: np.ndarray,
        confidence_threshold: Optional[float] = None,
        weak_threshold: Optional[float] = None
    ) -> Tuple[List[DetectionItem], List[DetectionItem]]:
        """
        Runs object detection on image array and returns:
          1. Primary detections (confidence >= confidence_threshold, default 0.15)
          2. Weak fallback detections (confidence between 0.10 and 0.15)
        Bounding box coordinates strictly match the original image pixel dimensions.
        Includes a second multi-scale pass at 1280x1280 when no person is detected.
        """
        conf_thresh = confidence_threshold if confidence_threshold is not None else settings.YOLO_CONFIDENCE_THRESHOLD
        weak_thresh = weak_threshold if weak_threshold is not None else getattr(settings, "YOLO_WEAK_CONFIDENCE_THRESHOLD", 0.10)
        iou_thresh = getattr(settings, "YOLO_IOU_THRESHOLD", 0.70)

        if not self._is_loaded or self._model is None:
            if not self.load_model():
                logger.warning("YOLO model unavailable. Returning empty detections.")
                return [], []

        if image_bgr is None or image_bgr.size == 0:
            return [], []

        t0 = time.perf_counter()
        try:
            min_thresh = min(conf_thresh, weak_thresh)
            # Pass 1: standard scale (640)
            results = self._model(
                image_bgr,
                imgsz=640,
                conf=min_thresh,
                iou=iou_thresh,
                device=self.device,
                verbose=False
            )
            detections, weak_detections = self._extract_detections(results, conf_thresh, weak_thresh)

            # Pass 2: Multi-scale 1280x1280 pass for small objects when no person is detected
            has_person = any(d.category == "person" for d in detections)
            if not has_person and getattr(settings, "YOLO_MULTI_SCALE_ENABLED", True):
                ms_device = self.device
                if ms_device == "cuda":
                    try:
                        import torch
                        if torch.cuda.is_available():
                            allocated_gb = torch.cuda.memory_allocated() / (1024 ** 3)
                            if allocated_gb > 3.5:
                                ms_device = "cpu"
                    except Exception:
                        ms_device = "cpu"

                try:
                    ms_results = self._model(
                        image_bgr,
                        imgsz=1280,
                        conf=min_thresh,
                        iou=iou_thresh,
                        device=ms_device,
                        verbose=False
                    )
                    ms_dets, ms_weaks = self._extract_detections(
                        ms_results,
                        conf_thresh,
                        weak_thresh,
                        start_det_idx=len(detections) + 1,
                        start_weak_idx=len(weak_detections) + 1
                    )

                    # Merge primary detections using IoU > 0.5
                    for cand in ms_dets:
                        max_iou = max([self._compute_box_iou(cand.bbox, ex.bbox) for ex in detections], default=0.0)
                        if max_iou <= 0.50:
                            cand.id = len(detections) + 1
                            cand.attributes["multi_scale_1280"] = True
                            detections.append(cand)

                    # Merge weak detections using IoU > 0.5
                    for cand in ms_weaks:
                        all_existing = detections + weak_detections
                        max_iou = max([self._compute_box_iou(cand.bbox, ex.bbox) for ex in all_existing], default=0.0)
                        if max_iou <= 0.50:
                            cand.id = len(weak_detections) + 1
                            cand.attributes["multi_scale_1280"] = True
                            weak_detections.append(cand)
                except Exception as ms_err:
                    logger.warning(f"Multi-scale 1280x1280 pass failed: {ms_err}")

            inference_ms = (time.perf_counter() - t0) * 1000
            logger.debug(
                f"YOLO detected {len(detections)} primary objects and {len(weak_detections)} weak objects "
                f"in {inference_ms:.2f}ms on {self.device}."
            )
            return detections, weak_detections
        except Exception as e:
            logger.error(f"Error during YOLO inference: {e}", exc_info=True)
            return [], []

    def detect(self, image_bgr: np.ndarray, confidence_threshold: Optional[float] = None) -> List[DetectionItem]:
        """
        Runs object detection on image array and returns structured DetectionItem objects.
        Bounding box coordinates strictly match the original image pixel dimensions.
        """
        primary_dets, _ = self.detect_with_weak(image_bgr, confidence_threshold=confidence_threshold)
        return primary_dets

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": "YOLO26m Detector",
            "model_path": str(self.model_path),
            "loaded": self._is_loaded,
            "device": self.device,
            "version": self._ultralytics_version or "ultralytics",
            "error": self._load_error,
            "status": "READY" if self._is_loaded else "STANDBY"
        }
