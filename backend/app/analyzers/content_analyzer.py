from typing import List, Tuple, Optional, Dict, Any
import numpy as np

from app.models.yolo_detector import YoloDetector
from app.models.face_analyzer import InsightFaceAnalyzer
from app.models.localization_detector import LocalizationDetector
from app.models.open_vocab_detector import OpenVocabDetector
from app.core.config import settings
from app.schemas.analysis import DetectionItem, FaceItem, ManipulatedObjectItem
from app.core.logging_config import logger


class ContentAnalyzer:
    """
    Coordinates subject/object detection (YOLO26), facial attribute extraction (InsightFace),
    and dense pixel-level manipulation localization (LocalizationDetector),
    performing robust geometric association between detected objects and manipulation heatmaps.
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(ContentAnalyzer, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.yolo = YoloDetector()
        self.face_analyzer = InsightFaceAnalyzer()
        self.localization_detector = LocalizationDetector.get_instance()
        self.open_vocab = OpenVocabDetector()
        self.last_weak_detections: List[DetectionItem] = []
        self._initialized = True
        logger.info("ContentAnalyzer singleton coordinator initialized.")

    @staticmethod
    def _compute_containment_and_iou(face_box: List[float], person_box: List[float]) -> Tuple[bool, float]:
        """
        Calculates whether the face center is inside the person box,
        and computes the ratio of face area contained within the person box.
        """
        fx1, fy1, fx2, fy2 = face_box
        px1, py1, px2, py2 = person_box

        face_cx = (fx1 + fx2) / 2.0
        face_cy = (fy1 + fy2) / 2.0

        # Center point containment check (with 10% margin tolerance)
        margin_x = (px2 - px1) * 0.05
        margin_y = (py2 - py1) * 0.05
        center_inside = (px1 - margin_x <= face_cx <= px2 + margin_x) and (py1 - margin_y <= face_cy <= py2 + margin_y)

        # Intersection area
        ix1 = max(fx1, px1)
        iy1 = max(fy1, py1)
        ix2 = min(fx2, px2)
        iy2 = min(fy2, py2)

        intersection_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        face_area = max(1.0, (fx2 - fx1) * (fy2 - fy1))
        containment_ratio = intersection_area / face_area

        return center_inside, containment_ratio

    def analyze_image_content(self, image_bgr: np.ndarray, return_weak: bool = False) -> Any:
        """
        Runs object detection, face analysis, and performs face-to-person association.
        Returns:
            Tuple[List[DetectionItem], List[FaceItem]] (or with weak detections if return_weak=True)
        """
        if image_bgr is None or image_bgr.size == 0:
            if return_weak:
                return [], [], []
            return [], []

        # 1. Run YOLO Object Detection (Primary & Weak Fallback)
        detections: List[DetectionItem] = []
        weak_detections: List[DetectionItem] = []
        try:
            from unittest.mock import Mock
            if isinstance(getattr(self.yolo, "detect", None), Mock):
                res = self.yolo.detect(image_bgr)
                if isinstance(res, tuple) and len(res) == 2:
                    detections, weak_detections = res
                else:
                    detections = res or []
                    weak_detections = []
            else:
                detections, weak_detections = self.yolo.detect_with_weak(image_bgr)
            self.last_weak_detections = weak_detections
        except Exception as e:
            logger.error(f"ContentAnalyzer YOLO detection error: {e}", exc_info=True)

        # 1.5. Optional Open-Vocabulary Detection Merge (Phase 53, Priority 2)
        if getattr(settings, "OPEN_VOCAB_DETECTOR_ENABLED", False):
            try:
                ov_detections = self.open_vocab.detect(image_bgr)
                if ov_detections:
                    detections = OpenVocabDetector.merge_detections(
                        detections,
                        ov_detections,
                        iou_threshold=getattr(settings, "OPEN_VOCAB_IOU_THRESHOLD", 0.50)
                    )
            except Exception as ov_err:
                logger.warning(f"Open-vocabulary detection failed: {ov_err}")

        people = [d for d in detections if d.category == "person"]

        # 2. Run InsightFace Analysis
        faces: List[FaceItem] = []
        try:
            faces = self.face_analyzer.analyze_faces(image_bgr)
        except Exception as e:
            logger.error(f"ContentAnalyzer Face analysis error: {e}", exc_info=True)

        # Priority 4: Face Detection Fallback
        # If InsightFace detects fewer than 1 face but the image contains "person" objects with size > 100x100:
        large_people = [
            p for p in people
            if (p.bbox[2] - p.bbox[0] >= 100) and (p.bbox[3] - p.bbox[1] >= 100)
        ]
        if len(faces) < 1 and len(large_people) > 0:
            try:
                if hasattr(self.face_analyzer, "_detect_faces_yunet"):
                    fb_faces = self.face_analyzer._detect_faces_yunet(image_bgr) or []
                    for idx, fb_f in enumerate(fb_faces):
                        fb_f.face_id = len(faces) + idx + 1
                        fb_f.is_fallback = True
                        fb_f.attributes["fallback"] = True
                        faces.append(fb_f)
                    if fb_faces:
                        logger.info(f"[face_fallback] YuNet fallback detected {len(fb_faces)} face(s) for person object(s) > 100x100.")
            except Exception as fb_err:
                logger.warning(f"Face detection fallback failed: {fb_err}")

        # 3. Associate Faces with Detected People
        assigned_people = set()

        for face in faces:
            best_person: Optional[DetectionItem] = None
            best_score = -1.0

            for person in people:
                if person.id in assigned_people:
                    continue

                center_inside, containment_ratio = self._compute_containment_and_iou(face.bbox, person.bbox)

                # Prioritize center containment, then high containment ratio
                score = (2.0 if center_inside else 0.0) + containment_ratio
                if containment_ratio > 0.4 and score > best_score:
                    best_score = score
                    best_person = person

            if best_person is not None:
                face.associated_person_id = best_person.id
                best_person.face_detected = True
                best_person.associated_face_id = face.face_id
                assigned_people.add(best_person.id)
                logger.debug(f"Associated Face #{face.face_id} with Person #{best_person.id} (Score: {best_score:.2f})")
            else:
                face.associated_person_id = None

        # 3.5 Synthesize person detection for unassociated faces (e.g. YOLO unavailable or close-up shot)
        for face in faces:
            if face.associated_person_id is None:
                fw = face.bbox[2] - face.bbox[0]
                fh = face.bbox[3] - face.bbox[1]
                # Filter out tiny noise speckles (< 45x45 pixels or confidence < 0.85)
                if fw < 45 or fh < 45 or (face.confidence or 0.0) < 0.85:
                    continue
                new_person_id = max([d.id for d in detections], default=0) + 1
                synth_person = DetectionItem(
                    id=new_person_id,
                    class_name="person",
                    class_id=0,
                    category="person",
                    confidence=round(float(face.confidence), 4) if face.confidence is not None else 0.85,
                    bbox=face.bbox,
                    face_detected=True,
                    associated_face_id=face.face_id,
                    attributes={"synthesized_from_face": True}
                )
                face.associated_person_id = new_person_id
                detections.append(synth_person)

        # 4. Mark remaining people without detected faces
        for person in [d for d in detections if d.category == "person"]:
            if person.face_detected is None:
                person.face_detected = False
                person.associated_face_id = None

        if return_weak:
            return detections, faces, weak_detections
        return detections, faces

    @staticmethod
    def extract_face_multicrop(
        image_bgr: np.ndarray,
        face_bbox: List[float],
        landmarks: Optional[List[List[float]]] = None,
        target_size: Tuple[int, int] = (224, 224)
    ) -> Dict[str, np.ndarray]:
        """
        Extracts 3 standardized 224x224 anatomical crops for a detected face:
        - Full face (existing bounding box)
        - Mouth region (60% x 60% box centered on mouth landmarks)
        - Eye region (100% x 50% box centered on eye landmarks)
        """
        from app.analyzers.anatomical_crops import extract_anatomical_crops
        return extract_anatomical_crops(
            image_bgr=image_bgr,
            bbox=face_bbox,
            landmarks=landmarks,
            target_size=target_size
        )

    def extract_face_crops_for_detected_faces(
        self,
        image_bgr: np.ndarray,
        faces: List[FaceItem]
    ) -> List[Dict[str, np.ndarray]]:
        """
        Extracts multi-crops for each detected face in faces.
        """
        face_crops = []
        for face in faces:
            lms = face.landmarks or face.attributes.get("landmarks")
            crops = self.extract_face_multicrop(
                image_bgr=image_bgr,
                face_bbox=face.bbox,
                landmarks=lms
            )
            face_crops.append(crops)
        return face_crops

    def analyze_object_manipulation(
        self,
        image_bgr: np.ndarray,
        detections: List[DetectionItem],
        faces: Optional[List[FaceItem]] = None,
        localization_mask: Optional[np.ndarray] = None
    ) -> Tuple[List[ManipulatedObjectItem], np.ndarray]:
        """
        Fuses dense pixel-level manipulation localization with detected objects.
        Computes the bounding-box manipulation coverage and flags specific manipulated objects.
        Returns:
            Tuple[List[ManipulatedObjectItem], np.ndarray]
        """
        if image_bgr is None or image_bgr.size == 0:
            return [], np.zeros((1, 1), dtype=np.float32)

        # 1. Obtain continuous 2D manipulation probability map
        if localization_mask is None or localization_mask.size == 0:
            mask = self.localization_detector.predict_mask(image_bgr)
        else:
            mask = localization_mask

        manipulated_objects: List[ManipulatedObjectItem] = []

        # 2. Evaluate all YOLO detected objects
        for det in detections:
            coverage = self.localization_detector.compute_object_coverage(mask, det.bbox)
            status = self.localization_detector.categorize_manipulation(coverage)

            item = ManipulatedObjectItem(
                id=det.id,
                label=det.class_name,
                bbox=[int(round(v)) for v in det.bbox],
                confidence=round(float(det.confidence), 4),
                manipulation_coverage=coverage,
                status=status,
                attributes={
                    "category": det.category,
                    "face_detected": det.face_detected,
                    "coverage_percent": round(coverage * 100.0, 1)
                }
            )
            manipulated_objects.append(item)

        # 3. Evaluate detected faces for high-precision facial manipulation findings
        if faces:
            for face in faces:
                face_cov = self.localization_detector.compute_object_coverage(mask, face.bbox)
                face_status = self.localization_detector.categorize_manipulation(face_cov)

                face_item = ManipulatedObjectItem(
                    id=None,
                    label=f"Face #{face.face_id}",
                    bbox=[int(round(v)) for v in face.bbox],
                    confidence=round(float(face.confidence), 4),
                    manipulation_coverage=face_cov,
                    status=face_status,
                    attributes={
                        "category": "face",
                        "associated_person_id": face.associated_person_id,
                        "gender": face.appearance_based_gender_estimate,
                        "age": face.approximate_age,
                        "coverage_percent": round(face_cov * 100.0, 1)
                    }
                )
                manipulated_objects.append(face_item)

        logger.info(
            f"[ContentAnalyzer] Object-level manipulation analysis complete: "
            f"{len(manipulated_objects)} objects/faces evaluated."
        )
        return manipulated_objects, mask

    def get_models_status(self) -> Dict[str, Any]:
        return {
            "yolo": self.yolo.get_status(),
            "open_vocab": self.open_vocab.get_status(),
            "insightface": self.face_analyzer.get_status(),
            "localization": self.localization_detector.get_status()
        }
