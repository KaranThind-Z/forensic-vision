"""
Candidate D Experimental Configuration (Phase 10.5 / Phase 10.6).

This module defines experimental threshold parameters for Candidate D
(Unified Multi-Factor Video Evidence Fusion) isolated strictly within the
evaluation namespace.

DO NOT import this into production runtime modules.
"""

from typing import Dict, Any


class CandidateDConfig:
    # 1. Global Synthetic Thresholds (UnivFD)
    GLOBAL_SYNTHETIC_HIGH: float = 0.65
    GLOBAL_AUTHENTIC_LOW: float = 0.35

    # 2. Local Peak Thresholds (TruFor localization peak)
    LOCAL_PEAK_HIGH_EVIDENCE: float = 0.70
    LOCAL_PEAK_MODERATE_EVIDENCE: float = 0.65
    LOCAL_PEAK_LOW_EVIDENCE: float = 0.40

    # 3. Whole-Frame Forgery Score Thresholds (TruFor classification head)
    FORGERY_SCORE_HIGH: float = 0.70
    FORGERY_SCORE_MODERATE: float = 0.60
    FORGERY_SCORE_LOW: float = 0.45

    # 4. Spatial Overlap Thresholds (Intersection with tracked face/subject)
    SPATIAL_OVERLAP_STRONG: float = 0.30  # >= 30% spatial overlap
    SPATIAL_OVERLAP_MINIMAL: float = 0.15

    # 5. Temporal Behavior Thresholds
    TEMPORAL_SUSPICIOUS_RATIO_MIN: float = 0.30

    def __init__(self, **kwargs):
        self.GLOBAL_SYNTHETIC_HIGH = kwargs.get("GLOBAL_SYNTHETIC_HIGH", self.GLOBAL_SYNTHETIC_HIGH)
        self.GLOBAL_AUTHENTIC_LOW = kwargs.get("GLOBAL_AUTHENTIC_LOW", self.GLOBAL_AUTHENTIC_LOW)
        self.LOCAL_PEAK_HIGH_EVIDENCE = kwargs.get("LOCAL_PEAK_HIGH_EVIDENCE", self.LOCAL_PEAK_HIGH_EVIDENCE)
        self.LOCAL_PEAK_MODERATE_EVIDENCE = kwargs.get("LOCAL_PEAK_MODERATE_EVIDENCE", self.LOCAL_PEAK_MODERATE_EVIDENCE)
        self.LOCAL_PEAK_LOW_EVIDENCE = kwargs.get("LOCAL_PEAK_LOW_EVIDENCE", self.LOCAL_PEAK_LOW_EVIDENCE)
        self.FORGERY_SCORE_HIGH = kwargs.get("FORGERY_SCORE_HIGH", self.FORGERY_SCORE_HIGH)
        self.FORGERY_SCORE_MODERATE = kwargs.get("FORGERY_SCORE_MODERATE", self.FORGERY_SCORE_MODERATE)
        self.FORGERY_SCORE_LOW = kwargs.get("FORGERY_SCORE_LOW", self.FORGERY_SCORE_LOW)
        self.SPATIAL_OVERLAP_STRONG = kwargs.get("SPATIAL_OVERLAP_STRONG", self.SPATIAL_OVERLAP_STRONG)
        self.SPATIAL_OVERLAP_MINIMAL = kwargs.get("SPATIAL_OVERLAP_MINIMAL", self.SPATIAL_OVERLAP_MINIMAL)
        self.TEMPORAL_SUSPICIOUS_RATIO_MIN = kwargs.get("TEMPORAL_SUSPICIOUS_RATIO_MIN", self.TEMPORAL_SUSPICIOUS_RATIO_MIN)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "GLOBAL_SYNTHETIC_HIGH": self.GLOBAL_SYNTHETIC_HIGH,
            "GLOBAL_AUTHENTIC_LOW": self.GLOBAL_AUTHENTIC_LOW,
            "LOCAL_PEAK_HIGH_EVIDENCE": self.LOCAL_PEAK_HIGH_EVIDENCE,
            "LOCAL_PEAK_MODERATE_EVIDENCE": self.LOCAL_PEAK_MODERATE_EVIDENCE,
            "LOCAL_PEAK_LOW_EVIDENCE": self.LOCAL_PEAK_LOW_EVIDENCE,
            "FORGERY_SCORE_HIGH": self.FORGERY_SCORE_HIGH,
            "FORGERY_SCORE_MODERATE": self.FORGERY_SCORE_MODERATE,
            "FORGERY_SCORE_LOW": self.FORGERY_SCORE_LOW,
            "SPATIAL_OVERLAP_STRONG": self.SPATIAL_OVERLAP_STRONG,
            "SPATIAL_OVERLAP_MINIMAL": self.SPATIAL_OVERLAP_MINIMAL,
            "TEMPORAL_SUSPICIOUS_RATIO_MIN": self.TEMPORAL_SUSPICIOUS_RATIO_MIN,
        }
