from typing import Any, Dict, List, Optional
import numpy as np
import time

from app.core.config import settings
from app.core.logging_config import logger
from app.models.base import BaseDetector
from app.schemas.analysis import DetectionItem


class OpenVocabDetector(BaseDetector):
    """
    Lightweight zero-shot / open-vocabulary object detector adapter (OWL-ViT via HuggingFace transformers).
    Allows detecting open-ended text queries beyond COCO 80 classes.
    Gated behind settings.OPEN_VOCAB_DETECTOR_ENABLED to preserve GPU VRAM on resource-constrained devices.
    """

    def __init__(self, model_id: Optional[str] = None):
        self.model_id = model_id or settings.OPEN_VOCAB_MODEL_ID
        self.prompt_classes = settings.OPEN_VOCAB_PROMPT_CLASSES
        self._pipeline = None
        self._is_loaded = False
        self._load_error: Optional[str] = None

    def load_model(self) -> bool:
        if self._is_loaded and self._pipeline is not None:
            return True

        if not settings.OPEN_VOCAB_DETECTOR_ENABLED:
            logger.info("Open-vocabulary detector is disabled by config (OPEN_VOCAB_DETECTOR_ENABLED=False).")
            return False

        try:
            logger.info(f"Loading Open-Vocabulary Detector [{self.model_id}]...")
            from transformers import pipeline

            device = 0 if settings.DEVICE == "cuda" else -1
            self._pipeline = pipeline(
                "zero-shot-object-detection",
                model=self.model_id,
                device=device
            )
            self._is_loaded = True
            self._load_error = None
            logger.info(f"Open-Vocabulary Detector [{self.model_id}] successfully initialized.")
            return True
        except Exception as e:
            self._is_loaded = False
            self._load_error = str(e)
            logger.warning(f"Could not initialize open-vocabulary detector ({self.model_id}): {e}")
            return False

    def detect(
        self,
        image_bgr: np.ndarray,
        prompt_classes: Optional[List[str]] = None,
        confidence_threshold: Optional[float] = None
    ) -> List[DetectionItem]:
        """
        Executes zero-shot prompt-based object detection on image array.
        """
        if not settings.OPEN_VOCAB_DETECTOR_ENABLED:
            return []

        if not self._is_loaded and not self.load_model():
            return []

        if image_bgr is None or image_bgr.size == 0:
            return []

        import cv2
        from PIL import Image

        thresh = confidence_threshold or settings.OPEN_VOCAB_CONFIDENCE_THRESHOLD
        queries = prompt_classes or self.prompt_classes

        t0 = time.perf_counter()
        try:
            # Convert BGR OpenCV image to RGB PIL image for transformers pipeline
            img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(img_rgb)

            raw_predictions = self._pipeline(pil_image, candidate_labels=queries, threshold=thresh)
            detections: List[DetectionItem] = []

            for idx, pred in enumerate(raw_predictions):
                box = pred.get("box", {})
                score = float(pred.get("score", 0.0))
                label = str(pred.get("label", "object")).lower()

                x1 = float(box.get("xmin", 0.0))
                y1 = float(box.get("ymin", 0.0))
                x2 = float(box.get("xmax", 0.0))
                y2 = float(box.get("ymax", 0.0))

                if label == "person":
                    cat = "person"
                elif label in ["dog", "cat", "animal"]:
                    cat = "animal"
                elif label in ["vehicle", "car"]:
                    cat = "vehicle"
                else:
                    cat = "object"

                detections.append(
                    DetectionItem(
                        id=idx + 1000,
                        class_name=label,
                        class_id=idx + 1000,
                        category=cat,
                        confidence=round(score, 4),
                        bbox=[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        face_detected=None,
                        associated_face_id=None,
                        attributes={"detector": "open_vocab_owlvit", "prompt": label},
                        is_weak_detection=(score < 0.25)
                    )
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.debug(f"Open-vocab detector found {len(detections)} objects in {elapsed_ms:.1f}ms.")
            return detections
        except Exception as e:
            logger.error(f"Open-vocabulary detection inference error: {e}", exc_info=True)
            return []

    @staticmethod
    def compute_iou(box_a: List[float], box_b: List[float]) -> float:
        """
        Computes standard Intersection-over-Union between two bounding boxes [x1, y1, x2, y2].
        """
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
        union = area_a + area_b - intersection

        return float(intersection / union) if union > 0 else 0.0

    @classmethod
    def merge_detections(
        cls,
        yolo_detections: List[DetectionItem],
        open_vocab_detections: List[DetectionItem],
        iou_threshold: float = 0.50
    ) -> List[DetectionItem]:
        """
        Merges open-vocabulary detections with YOLO detections based on IoU overlap:
        - If an open_vocab box overlaps with a YOLO box (IoU > iou_threshold), tags the YOLO detection
          with open-vocab metadata and keeps the higher confidence.
        - If an open_vocab box has IoU <= iou_threshold with all YOLO boxes, appends it as a new detection.
        """
        if not open_vocab_detections:
            return list(yolo_detections)

        merged = list(yolo_detections)
        max_id = max([d.id for d in merged], default=0)

        for ov_item in open_vocab_detections:
            matched_yolo = None
            best_iou = 0.0

            for y_item in merged:
                iou = cls.compute_iou(ov_item.bbox, y_item.bbox)
                if iou > best_iou:
                    best_iou = iou
                    matched_yolo = y_item

            if best_iou > iou_threshold and matched_yolo is not None:
                # Merge into existing detection
                matched_yolo.attributes["open_vocab_corroborated"] = True
                matched_yolo.attributes["open_vocab_label"] = ov_item.class_name
                matched_yolo.attributes["open_vocab_conf"] = ov_item.confidence
                # If open_vocab is more specific/confident, record alternative label
                if ov_item.confidence > matched_yolo.confidence:
                    matched_yolo.attributes["open_vocab_higher_conf"] = True
            else:
                # New open-vocabulary object detected
                max_id += 1
                ov_item.id = max_id
                merged.append(ov_item)

        return merged

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": "OWL-ViT Open Vocabulary Detector",
            "model_id": self.model_id,
            "enabled": settings.OPEN_VOCAB_DETECTOR_ENABLED,
            "loaded": self._is_loaded,
            "error": self._load_error,
            "status": "READY" if self._is_loaded else ("DISABLED" if not settings.OPEN_VOCAB_DETECTOR_ENABLED else "STANDBY")
        }
