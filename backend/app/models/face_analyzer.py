import time
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from app.core.config import settings
from app.core.logging_config import logger
from app.models.base import BaseFaceAnalyzer
from app.schemas.analysis import FaceItem


class InsightFaceAnalyzer(BaseFaceAnalyzer):
    """
    InsightFace adapter (buffalo_l) with OpenCV YuNet & Haar cascade fallback
    for face detection, approximate age, and appearance-based gender estimation.
    
    IMPORTANT ETHICAL & TECHNICAL CONSTRAINTS:
    - Gender must always be explicitly labeled as 'appearance_based_gender_estimate'
    - Age must always be explicitly labeled as 'approximate_age'
    - Non-blocking initialization allows backend to operate even if InsightFace package is absent
    """
    def __init__(self, model_name: str = "buffalo_l", root_dir: Optional[str] = None):
        self.model_name = model_name
        self.root_dir = Path(root_dir or settings.INSIGHTFACE_MODEL_PATH)
        self._app = None
        self._yunet_path = self._find_yunet_model()
        self._yunet_detector = None
        self._genderage_path = self._find_genderage_model()
        self._genderage_net = None
        self._is_loaded = False
        self._load_error: Optional[str] = None
        self._device: str = "cpu"
        self._engine_type: str = "InsightFace"
        self._secondary_gender_classifier = None
        self._secondary_gender_loaded = False

    def _find_yunet_model(self) -> Path:
        candidates = [
            Path(settings.MODELS_DIR) / "forensic" / "face_detection_yunet_2023mar.onnx",
            Path(settings.BASE_DIR) / "models" / "forensic" / "face_detection_yunet_2023mar.onnx",
            Path(__file__).resolve().parent.parent.parent / "models" / "forensic" / "face_detection_yunet_2023mar.onnx",
            Path(__file__).resolve().parent.parent.parent.parent / "models" / "forensic" / "face_detection_yunet_2023mar.onnx",
            Path("models/forensic/face_detection_yunet_2023mar.onnx"),
            Path("../models/forensic/face_detection_yunet_2023mar.onnx"),
        ]
        for c in candidates:
            if c.exists():
                return c.resolve()
        return Path(settings.MODELS_DIR) / "forensic" / "face_detection_yunet_2023mar.onnx"

    def _find_genderage_model(self) -> Optional[Path]:
        candidates = [
            Path(settings.MODELS_DIR) / "insightface" / "buffalo_l" / "models" / "buffalo_l" / "genderage.onnx",
            Path(settings.MODELS_DIR) / "insightface" / "genderage.onnx",
            Path(settings.BASE_DIR) / "models" / "insightface" / "buffalo_l" / "models" / "buffalo_l" / "genderage.onnx",
            Path(__file__).resolve().parent.parent.parent / "models" / "insightface" / "buffalo_l" / "models" / "buffalo_l" / "genderage.onnx",
            Path(__file__).resolve().parent.parent.parent.parent / "models" / "insightface" / "buffalo_l" / "models" / "buffalo_l" / "genderage.onnx",
            Path("models/insightface/buffalo_l/models/buffalo_l/genderage.onnx"),
            Path("../models/insightface/buffalo_l/models/buffalo_l/genderage.onnx"),
        ]
        for c in candidates:
            if c.exists():
                return c.resolve()
        return None

    def _estimate_demographics(self, image_bgr: np.ndarray, bbox: List[float]) -> Tuple[Optional[float], Optional[float], str, Optional[float]]:
        """
        Runs OpenCV DNN inference on genderage.onnx for the cropped face region.
        Returns (approximate_age, age_confidence, appearance_based_gender_estimate, gender_confidence).
        """
        if self._genderage_net is None and self._genderage_path is not None and self._genderage_path.exists():
            try:
                self._genderage_net = cv2.dnn.readNetFromONNX(str(self._genderage_path))
                logger.info(f"Loaded InsightFace genderage.onnx via OpenCV DNN from {self._genderage_path}")
            except Exception as e:
                logger.warning(f"Failed to load genderage.onnx: {e}")
                self._genderage_net = False

        if not self._genderage_net or self._genderage_net is False:
            return None, None, "Unspecified (Appearance-based)", None

        try:
            h, w = image_bgr.shape[:2]
            x1 = max(0, int(bbox[0]))
            y1 = max(0, int(bbox[1]))
            x2 = min(w, int(bbox[2]))
            y2 = min(h, int(bbox[3]))

            if x2 <= x1 or y2 <= y1:
                return None, None, "Unspecified (Appearance-based)", None

            face_crop = image_bgr[y1:y2, x1:x2]
            if face_crop.size == 0:
                return None, None, "Unspecified (Appearance-based)", None

            blob = cv2.dnn.blobFromImage(face_crop, scalefactor=1.0, size=(96, 96), mean=(0, 0, 0), swapRB=True)
            self._genderage_net.setInput(blob)
            out = self._genderage_net.forward()[0]

            g0, g1 = float(out[0]), float(out[1])
            age_raw = float(out[2]) * 100.0
            approx_age = round(max(1.0, min(100.0, age_raw)), 1)

            # Softmax confidence on gender logits
            exp_g0 = np.exp(g0)
            exp_g1 = np.exp(g1)
            sum_exp = exp_g0 + exp_g1
            if exp_g1 > exp_g0:
                gender_str = "Male (Appearance-based)"
                conf = round(float(exp_g1 / sum_exp), 2)
            else:
                gender_str = "Female (Appearance-based)"
                conf = round(float(exp_g0 / sum_exp), 2)

            crop_w = x2 - x1
            crop_h = y2 - y1
            res_ratio = min(crop_w, crop_h) / 64.0
            age_conf = round(float(np.clip(0.50 + 0.45 * min(1.0, res_ratio), 0.40, 0.95)), 2)

            return approx_age, age_conf, gender_str, conf
        except Exception as e:
            logger.debug(f"Demographic estimation failed for face crop: {e}")
            return None, None, "Unspecified (Appearance-based)", None

    def _get_secondary_classifier(self):
        if not getattr(settings, "GENDER_ENSEMBLE_ENABLED", True):
            return None
        if self._secondary_gender_loaded:
            return self._secondary_gender_classifier
        try:
            from transformers import pipeline
            device = 0 if getattr(settings, "DEVICE", "cpu") == "cuda" else -1
            model_id = getattr(settings, "GENDER_ENSEMBLE_MODEL_ID", "rizvandwiki/gender-classification")
            self._secondary_gender_classifier = pipeline(
                "image-classification",
                model=model_id,
                device=device
            )
            self._secondary_gender_loaded = True
            logger.info(f"Secondary gender classifier [{model_id}] loaded for ensemble voting.")
        except Exception as e:
            logger.warning(f"Could not load secondary gender classifier: {e}")
            self._secondary_gender_classifier = None
            self._secondary_gender_loaded = True
        return self._secondary_gender_classifier

    def _predict_secondary_gender(self, face_crop: np.ndarray) -> Tuple[Optional[str], Optional[float]]:
        clf = self._get_secondary_classifier()
        if clf is None or face_crop is None or face_crop.size == 0:
            return None, None
        try:
            from PIL import Image
            rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_crop)
            res = clf(pil_img)
            if res and len(res) > 0:
                top = res[0]
                label = "Male" if top.get("label", "").lower() == "male" else "Female"
                conf = float(top.get("score", 0.0))
                return label, conf
        except Exception as e:
            logger.debug(f"Secondary gender classification error: {e}")
        return None, None

    def _evaluate_gender_ensemble(
        self,
        primary_label: str,
        primary_conf: float,
        face_crop: np.ndarray
    ) -> Tuple[str, float, Optional[bool], bool, Optional[str], Optional[float]]:
        """
        Combines InsightFace primary demographic estimate with secondary image classifier.
        Applies demographic abstention when confidence < threshold (0.70) or models disagree.
        Returns:
            (display_estimate, combined_confidence, ensemble_agreement, is_abstained, sec_label, sec_conf)
        """
        abstention_thresh = getattr(settings, "GENDER_ABSTENTION_THRESHOLD", 0.70)
        sec_label, sec_conf = self._predict_secondary_gender(face_crop)

        if sec_label is not None and sec_conf is not None:
            norm_primary = "Male" if "Male" in primary_label else "Female"
            if norm_primary == sec_label:
                agreement = True
                combined_conf = round(float((primary_conf + sec_conf) / 2.0), 4)
                candidate_gender = norm_primary
            else:
                agreement = False
                combined_conf = round(float(abs(primary_conf - sec_conf)), 4)
                candidate_gender = "Disagreement"
        else:
            agreement = None
            combined_conf = round(float(primary_conf), 4)
            candidate_gender = "Male" if "Male" in primary_label else "Female"

        # Demographic abstention rule (Priority 3.3)
        if combined_conf < abstention_thresh or agreement is False:
            display_str = "Demographics suppressed (low confidence)"
            is_abstained = True
        else:
            display_str = f"{candidate_gender} (Appearance-based)"
            is_abstained = False

        return display_str, combined_conf, agreement, is_abstained, sec_label, sec_conf


    def load_model(self) -> bool:
        """
        Loads InsightFace FaceAnalysis engine or OpenCV YuNet fallback once and reuses the instance.
        """
        if self._is_loaded and (self._app is not None or self._yunet_detector is not None or self._yunet_path.exists()):
            return True

        # 1. Attempt InsightFace loading
        try:
            from insightface.app import FaceAnalysis
            
            self.root_dir.mkdir(parents=True, exist_ok=True)
            self._device = "cuda" if settings.DEVICE == "cuda" else "cpu"
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if self._device == "cuda" else ['CPUExecutionProvider']

            logger.info(f"Loading InsightFace ({self.model_name}) from {self.root_dir} on providers: {providers}...")
            
            self._app = FaceAnalysis(
                name=self.model_name,
                root=str(self.root_dir),
                providers=providers,
                allowed_modules=['detection', 'genderage']
            )
            ctx_id = 0 if self._device == "cuda" else -1
            self._app.prepare(ctx_id=ctx_id, det_size=(640, 640), det_thresh=settings.FACE_CONFIDENCE_THRESHOLD)
            
            self._is_loaded = True
            self._engine_type = "InsightFace"
            self._load_error = None
            logger.info(f"InsightFace analyzer ({self.model_name}) successfully loaded on {self._device}.")
            return True
        except (ImportError, Exception) as e:
            logger.info(f"InsightFace model unavailable ({e}). Initializing high-performance OpenCV YuNet detector fallback...")

        # 2. Native OpenCV YuNet Fallback (face_detection_yunet_2023mar.onnx)
        if self._yunet_path.exists():
            try:
                self._is_loaded = True
                self._engine_type = "YuNet"
                self._load_error = None
                logger.info(f"OpenCV YuNet face detector successfully initialized from {self._yunet_path}.")
                return True
            except Exception as e:
                logger.warning(f"YuNet initialization failed: {e}")

        # 3. Haar Cascade Fallback
        try:
            if hasattr(cv2, 'CascadeClassifier') and hasattr(cv2, 'data'):
                cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                if os.path.exists(cascade_path):
                    self._is_loaded = True
                    self._engine_type = "HaarCascade"
                    self._load_error = None
                    logger.info(f"Haar cascade face detector initialized as secondary fallback.")
                    return True
        except Exception as e:
            logger.warning(f"Haar cascade fallback failed: {e}")

        self._is_loaded = False
        self._load_error = "No face detection engine could be initialized."
        return False

    def _detect_faces_yunet(self, image_bgr: np.ndarray) -> List[FaceItem]:
        """Detects faces using OpenCV's SOTA YuNet ONNX model."""
        if not self._yunet_path.exists():
            return []
        h, w = image_bgr.shape[:2]
        detector = cv2.FaceDetectorYN_create(
            str(self._yunet_path),
            "",
            (w, h),
            score_threshold=settings.FACE_CONFIDENCE_THRESHOLD,
            nms_threshold=0.3
        )
        detector.setInputSize((w, h))
        _, raw_faces = detector.detect(image_bgr)
        
        face_items: List[FaceItem] = []
        if raw_faces is not None and len(raw_faces) > 0:
            for idx, f in enumerate(raw_faces):
                box = [float(f[0]), float(f[1]), float(f[0] + f[2]), float(f[1] + f[3])]
                conf = float(f[14]) if len(f) > 14 else 0.90
                approx_age, a_conf, gender_est, g_conf = self._estimate_demographics(image_bgr, box)
                yunet_landmarks = [
                    [float(f[4]), float(f[5])],
                    [float(f[6]), float(f[7])],
                    [float(f[8]), float(f[9])],
                    [float(f[10]), float(f[11])],
                    [float(f[12]), float(f[13])]
                ] if len(f) >= 14 else None
                face_items.append(
                    FaceItem(
                        face_id=idx + 1,
                        confidence=round(conf, 4),
                        bbox=[round(box[0], 2), round(box[1], 2), round(box[2], 2), round(box[3], 2)],
                        approximate_age=approx_age,
                        age_confidence=a_conf,
                        appearance_based_gender_estimate=gender_est,
                        gender_confidence=g_conf,
                        associated_person_id=None,
                        face_quality=round(conf, 4),
                        is_fallback=True,
                        landmarks=yunet_landmarks,
                        attributes={"has_landmarks": True, "detector": "YuNet", "landmark_count": 5, "fallback": True, "landmarks": yunet_landmarks}
                    )
                )
        return face_items

    def _detect_faces_haar(self, image_bgr: np.ndarray) -> List[FaceItem]:
        """Detects faces using Haar cascades if available."""
        try:
            if not hasattr(cv2, 'CascadeClassifier') or not hasattr(cv2, 'data'):
                return []
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            if not os.path.exists(cascade_path):
                return []
            cascade = cv2.CascadeClassifier(cascade_path)
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
            face_items: List[FaceItem] = []
            for idx, (x, y, w, h) in enumerate(faces):
                box = [float(x), float(y), float(x + w), float(y + h)]
                approx_age, a_conf, gender_est, g_conf = self._estimate_demographics(image_bgr, box)
                face_items.append(
                    FaceItem(
                        face_id=idx + 1,
                        confidence=0.85,
                        bbox=[round(box[0], 2), round(box[1], 2), round(box[2], 2), round(box[3], 2)],
                        approximate_age=approx_age,
                        age_confidence=a_conf,
                        appearance_based_gender_estimate=gender_est,
                        gender_confidence=g_conf,
                        associated_person_id=None,
                        face_quality=0.85,
                        attributes={"has_landmarks": False, "detector": "HaarCascade"}
                    )
                )
            return face_items
        except Exception as e:
            logger.debug(f"Haar cascade detection skipped: {e}")
            return []

    def analyze_faces(self, image_bgr: np.ndarray) -> List[FaceItem]:
        """
        Detects faces in the image and extracts approximate age and appearance-based gender estimate.
        Returns a list of structured FaceItem objects.
        """
        if not self._is_loaded:
            if not self.load_model():
                logger.warning("Face analyzer not loaded. Skipping facial attribute extraction.")
                return []

        if image_bgr is None or image_bgr.size == 0:
            return []

        t0 = time.perf_counter()
        face_items: List[FaceItem] = []

        # 1. Try InsightFace if loaded
        if self._app is not None:
            try:
                faces = self._app.get(image_bgr)
                for idx, face in enumerate(faces):
                    bbox = face.bbox.tolist() if hasattr(face, "bbox") else [0, 0, 0, 0]
                    det_score = float(face.det_score) if hasattr(face, "det_score") else 1.0
                    approx_age = float(face.age) if hasattr(face, "age") and face.age is not None else None
                    # Extract true softmax confidence from genderage.onnx
                    demo_age, demo_age_conf, demo_gender, demo_g_conf = self._estimate_demographics(image_bgr, bbox)
                    p_label = "Male" if (demo_gender and "Male" in demo_gender) else ("Female" if (demo_gender and "Female" in demo_gender) else ("Male" if getattr(face, "gender", None) == 1 else "Female"))
                    p_conf = demo_g_conf if demo_g_conf is not None else 0.75

                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    h_img, w_img = image_bgr.shape[:2]
                    face_crop = image_bgr[max(0, y1):min(h_img, y2), max(0, x1):min(w_img, x2)]

                    final_gender, comb_g_conf, g_agrees, g_abstain, sec_lbl, sec_sc = self._evaluate_gender_ensemble(
                        primary_label=p_label,
                        primary_conf=p_conf,
                        face_crop=face_crop
                    )

                    effective_age = demo_age if demo_age is not None else approx_age
                    effective_age_conf = demo_age_conf if demo_age_conf is not None else round(float(np.clip(det_score * 0.90, 0.50, 0.95)), 2)

                    face_landmarks = face.kps.tolist() if (hasattr(face, "kps") and face.kps is not None) else None
                    face_items.append(
                        FaceItem(
                            face_id=idx + 1,
                            confidence=round(det_score, 4),
                            bbox=[round(float(bbox[0]), 2), round(float(bbox[1]), 2), round(float(bbox[2]), 2), round(float(bbox[3]), 2)],
                            approximate_age=round(effective_age, 1) if effective_age is not None else None,
                            age_confidence=effective_age_conf if effective_age is not None else None,
                            appearance_based_gender_estimate=final_gender,
                            gender_confidence=comb_g_conf,
                            gender_abstention=g_abstain,
                            gender_ensemble_agreement=g_agrees,
                            associated_person_id=None,
                            face_quality=round(det_score, 4),
                            landmarks=face_landmarks,
                            attributes={
                                "has_landmarks": hasattr(face, "kps") and face.kps is not None,
                                "landmark_count": len(face.kps) if hasattr(face, "kps") and face.kps is not None else 0,
                                "landmarks": face_landmarks,
                                "primary_gender": p_label,
                                "primary_gender_conf": round(p_conf, 4),
                                "secondary_gender": sec_lbl,
                                "secondary_gender_conf": round(sec_sc, 4) if sec_sc is not None else None,
                            }
                        )
                    )
            except Exception as e:
                logger.warning(f"InsightFace get() error: {e}. Falling back to YuNet.")

        # 2. Fallback to YuNet if InsightFace returned no faces or is unavailable
        if not face_items:
            face_items = self._detect_faces_yunet(image_bgr) or []

        # 3. Fallback to Haar cascade if YuNet returned no faces
        if not face_items:
            face_items = self._detect_faces_haar(image_bgr) or []

        # 4. Demographic Enrichment Sweep
        for f in face_items:
            if f.approximate_age is None or f.appearance_based_gender_estimate == "Unspecified (Appearance-based)":
                age, a_conf, gender, g_conf = self._estimate_demographics(image_bgr, f.bbox)
                if age is not None:
                    f.approximate_age = age
                    f.age_confidence = a_conf
                if gender and gender != "Unspecified (Appearance-based)":
                    h_img, w_img = image_bgr.shape[:2]
                    x1, y1, x2, y2 = [int(v) for v in f.bbox]
                    crop = image_bgr[max(0, y1):min(h_img, y2), max(0, x1):min(w_img, x2)]
                    final_g, comb_c, agree, abstain, _, _ = self._evaluate_gender_ensemble(
                        primary_label=gender,
                        primary_conf=g_conf or 0.70,
                        face_crop=crop
                    )
                    f.appearance_based_gender_estimate = final_g
                    f.gender_confidence = comb_c
                    f.gender_abstention = abstain
                    f.gender_ensemble_agreement = agree

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.debug(f"Face analyzer detected {len(face_items)} faces in {elapsed_ms:.2f}ms.")
        return face_items

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": f"Face Analyzer ({self._engine_type})",
            "model_path": str(self.root_dir),
            "loaded": self._is_loaded,
            "device": self._device,
            "error": self._load_error,
            "status": "READY" if self._is_loaded else "STANDBY"
        }

