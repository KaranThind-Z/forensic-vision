"""
Standardized Data Models for Zero-Training Detector Prototypes.

This module defines the immutable result container contract used across all
isolated detector adapters.
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class DetectorResult:
    """
    Standardized inference result returned by every detector adapter.
    """
    model_name: str
    model_version: str
    modality: str  # 'image' or 'video'
    prediction_score: float  # Calibrated probability [0.0, 1.0] of being MANIPULATED/FAKE
    prediction_label: str  # 'AUTHENTIC' or 'MANIPULATED' (based on standard threshold 0.5)
    raw_output: Any  # Raw model output (logits, tensor values, etc.)
    inference_time_ms: float
    input_metadata: Dict[str, Any] = field(default_factory=dict)
    model_metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "modality": self.modality,
            "prediction_score": round(self.prediction_score, 6),
            "prediction_label": self.prediction_label,
            "raw_output": str(self.raw_output),
            "inference_time_ms": round(self.inference_time_ms, 2),
            "input_metadata": self.input_metadata,
            "model_metadata": self.model_metadata,
            "error": self.error,
        }
