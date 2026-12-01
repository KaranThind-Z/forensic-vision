from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import numpy as np
from pathlib import Path

from app.schemas.analysis import DetectionItem, EvidenceItem, GlobalForensicResult, ForensicsReport


class BaseDetector(ABC):
    """
    Abstract interface for general object, person, and animal detectors.
    Allows seamlessly swapping YOLO, Grounding DINO, RT-DETR, or future vision backends.
    """
    @abstractmethod
    def load_model(self) -> bool:
        """Loads weights and prepares inference engine."""
        pass

    @abstractmethod
    def detect(self, image_bgr: np.ndarray, confidence_threshold: float = 0.25) -> List[DetectionItem]:
        """Performs detection and returns standardized DetectionItems."""
        pass

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Returns model health, readiness, device, and checkpoint information."""
        pass


class BaseFaceAnalyzer(ABC):
    """
    Abstract interface for facial detection, attribute estimation, and facial landmarking.
    Isolates InsightFace or alternative face analysis engines.
    """
    @abstractmethod
    def load_model(self) -> bool:
        """Loads weights and prepares inference engine."""
        pass

    @abstractmethod
    def analyze_faces(self, image_bgr: np.ndarray) -> List[Any]:
        """
        Detects faces, calculates approximate age and appearance-based gender estimate.
        Must never report gender as a biological fact.
        """
        pass

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Returns model health, readiness, device, and checkpoint information."""
        pass


class BaseForensicAnalyzer(ABC):
    """
    Abstract interface for whole-image forensic models.
    Supports global authenticity classification.
    """
    @abstractmethod
    def load_model(self) -> bool:
        """Loads weights and prepares inference engine."""
        pass

    @abstractmethod
    def analyze(self, image_bgr: np.ndarray) -> GlobalForensicResult:
        """Performs forensic inspection and produces a GlobalForensicResult."""
        pass

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Returns model health, readiness, and checkpoint status."""
        pass


class BaseLocalForensicAnalyzer(ABC):
    """
    Abstract interface for pixel-level local manipulation & forgery localization models.
    """
    @abstractmethod
    def load_model(self) -> bool:
        """Loads weights and prepares inference engine."""
        pass

    @abstractmethod
    def run_raw_inference(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        """Performs raw local forensic localization and returns continuous anomaly maps."""
        pass

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Returns model health, readiness, and checkpoint status."""
        pass


class BaseVideoAnalyzer(ABC):
    """
    Abstract interface for temporal and multi-frame video forensic analyzers.
    """
    @abstractmethod
    def load_model(self) -> bool:
        """Loads weights and prepares inference engine."""
        pass

    @abstractmethod
    def analyze_stream(self, video_path: Path) -> Dict[str, Any]:
        """Performs frame-by-frame and temporal analysis over a video stream."""
        pass

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Returns model health, readiness, and checkpoint status."""
        pass
