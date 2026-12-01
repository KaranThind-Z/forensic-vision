from typing import Optional, Dict, Any
import numpy as np

from app.models.global_forensics import GlobalForensicDetector
from app.models.local_forensics import LocalForensicDetector
from app.schemas.analysis import GlobalForensicResult


class ForensicAnalyzer:
    """
    Coordinates global whole-image forensic detection and localized manipulation detection.
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(ForensicAnalyzer, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self.global_detector = GlobalForensicDetector()
        self.local_detector = LocalForensicDetector()
        self._initialized = True

    def analyze_image_forensics(
        self,
        image_bgr: np.ndarray,
        use_tta: Optional[bool] = None,
        tta_minimal: bool = False
    ) -> Optional[GlobalForensicResult]:
        """
        Executes whole-image forensic authenticity analysis.
        """
        if image_bgr is None or image_bgr.size == 0:
            return None
        return self.global_detector.analyze(image_bgr, use_tta=use_tta, tta_minimal=tta_minimal)

    def get_models_status(self) -> Dict[str, Any]:
        return {
            "global_forensics": self.global_detector.get_status(),
            "local_forensics": self.local_detector.get_status()
        }
