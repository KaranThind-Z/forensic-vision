"""
Pretrained Dense Manipulation Localization Detector Adapter.
Generates 2D pixel-level manipulation probability maps and performs
object-level bounding box intersection to detect manipulated elements.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from app.core.config import settings
from app.core.logging_config import logger
from app.models.base import BaseLocalForensicAnalyzer
from app.models.local_forensics import LocalForensicDetector


class LocalizationDetector(BaseLocalForensicAnalyzer):
    """
    Dense Pixel-Level Manipulation Localization & Object Forensics Adapter.
    Outputs continuous 2D manipulation probability map in [0.0, 1.0].
    """
    _instance = None

    @classmethod
    def get_instance(cls, weights_path: Optional[str] = None, device: Optional[str] = None):
        if cls._instance is None:
            cls._instance = cls(weights_path=weights_path, device=device)
        return cls._instance

    @classmethod
    def reset_instance(cls):
        cls._instance = None

    def __init__(self, weights_path: Optional[str] = None, device: Optional[str] = None):
        self.weights_path = Path(weights_path or settings.LOCAL_FORENSIC_WEIGHTS_PATH)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.local_forensic_detector = LocalForensicDetector(
            weights_path=str(self.weights_path),
            device=self.device
        )
        self._is_loaded = False

    def load_model(self) -> bool:
        """Loads pretrained dense localization backbone."""
        success = self.local_forensic_detector.load_model()
        self._is_loaded = success
        return success

    def run_raw_inference(self, image_bgr: np.ndarray, **kwargs) -> Dict[str, Any]:
        """Fulfills BaseLocalForensicAnalyzer interface."""
        if not self._is_loaded:
            self.load_model()
        return self.local_forensic_detector.run_raw_inference(image_bgr, **kwargs)

    def predict_mask(self, image_bgr: np.ndarray) -> np.ndarray:
        """
        Takes an image array and generates a 2D continuous manipulation probability map [0.0, 1.0].
        Shape: (H, W) matching the input image dimensions.
        """
        if image_bgr is None or image_bgr.size == 0:
            return np.zeros((1, 1), dtype=np.float32)

        h, w = image_bgr.shape[:2]
        if not self._is_loaded:
            self.load_model()

        res = self.local_forensic_detector.run_raw_inference(image_bgr)
        if not res.get("success", False):
            # Fallback to zeros if model execution failed
            return np.zeros((h, w), dtype=np.float32)

        loc_map = res.get("anomaly_gated_map")
        if loc_map is None:
            loc_map = res.get("localization_map")

        if loc_map is None or loc_map.size == 0:
            return np.zeros((h, w), dtype=np.float32)

        if loc_map.shape[:2] != (h, w):
            loc_map = cv2.resize(loc_map, (w, h), interpolation=cv2.INTER_LINEAR)

        # Clip values to [0.0, 1.0]
        mask = np.clip(loc_map.astype(np.float32), 0.0, 1.0)
        return mask

    @staticmethod
    def compute_object_coverage(mask: np.ndarray, bbox: List[Union[int, float]]) -> float:
        """
        Computes manipulation coverage for an object bounding box:
        manipulation_coverage = (sum of mask values inside bbox) / (area of bbox)
        """
        if mask is None or mask.size == 0 or len(bbox) < 4:
            return 0.0

        h, w = mask.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]

        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))

        crop = mask[y1:y2, x1:x2]
        area = (x2 - x1) * (y2 - y1)
        if area <= 0 or crop.size == 0:
            return 0.0

        coverage = float(np.sum(crop) / float(area))
        return round(float(np.clip(coverage, 0.0, 1.0)), 4)

    @staticmethod
    def categorize_manipulation(coverage: float) -> str:
        """
        Applies standardized threshold rules:
        - coverage > 0.5: LIKELY MANIPULATED
        - 0.2 < coverage <= 0.5: POSSIBLY MANIPULATED
        - coverage <= 0.2: NO EVIDENCE OF MANIPULATION
        """
        if coverage > 0.50:
            return "LIKELY MANIPULATED"
        elif coverage > 0.20:
            return "POSSIBLY MANIPULATED"
        else:
            return "NO EVIDENCE OF MANIPULATION"

    def get_status(self) -> Dict[str, Any]:
        return {
            "model_name": "DeCLIP_LocalizationDetector",
            "device": self.device,
            "weights_path": str(self.weights_path),
            "is_loaded": self._is_loaded,
            "status": "READY" if self._is_loaded else ("STANDBY" if self.weights_path.exists() else "UNAVAILABLE")
        }
