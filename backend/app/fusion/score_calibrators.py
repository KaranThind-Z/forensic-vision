"""
Base Detector Score Calibrators using Platt Scaling.
Maps raw detector outputs (GenD, UnivFD, TruFor, FTCN) into well-calibrated posterior probabilities.
calibrated_score = 1 / (1 + exp(-(a * raw_score + b)))
"""

import json
import os
import math
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score


DEFAULT_CALIBRATION_PARAMS = {
    "gend": {"a": 4.5, "b": -2.25, "enabled": True},
    "univfd": {"a": 5.0, "b": -2.5, "enabled": True},
    "trufor": {"a": 3.0, "b": -1.5, "enabled": True},
    "ftcn": {"a": 1.0, "b": 0.0, "enabled": False},  # FTCN uses linear min-max
    "frequency": {"a": 4.0, "b": -2.0, "enabled": True}
}


class ScoreCalibrator:
    """
    Applies fitted Platt scaling transformations to raw model confidence scores.
    """
    def __init__(self, params_path: Optional[str] = None):
        if params_path:
            self.params_path = params_path
        else:
            p14 = os.path.join(
                os.path.dirname(__file__), "..", "..", "evaluation", "zero_training_detectors", "phase_14_calibration_params.json"
            )
            p12 = os.path.join(
                os.path.dirname(__file__), "..", "..", "evaluation", "zero_training_detectors", "phase_12_calibration_params.json"
            )
            self.params_path = p14 if os.path.exists(p14) else p12

        self.params: Dict[str, Dict[str, Any]] = DEFAULT_CALIBRATION_PARAMS.copy()
        self._load_params()

    def _load_params(self):
        if os.path.exists(self.params_path):
            try:
                with open(self.params_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if "calibrators" in loaded:
                        self.params.update(loaded["calibrators"])
            except Exception as e:
                print(f"[ScoreCalibrator] Warning: Could not load calibration params: {e}")

    def calibrate(self, detector_name: str, raw_score: float) -> float:
        """Applies Platt scaling sigmoid(a * score + b) if enabled."""
        det_key = detector_name.lower()
        cfg = self.params.get(det_key)
        if not cfg or not cfg.get("enabled", True):
            return float(np.clip(raw_score, 0.0, 1.0))

        a = cfg.get("a", 1.0)
        b = cfg.get("b", 0.0)

        # Numerical stability clip
        z = np.clip(a * raw_score + b, -30.0, 30.0)
        prob = 1.0 / (1.0 + math.exp(-z))
        return float(np.clip(prob, 0.0, 1.0))


def fit_platt_scaling(
    raw_scores: np.ndarray,
    y_true: np.ndarray,
    detector_name: str
) -> Tuple[float, float, Dict[str, float]]:
    """
    Fits 1D Logistic Regression (Platt scaling) on detector raw scores.
    Returns (a, b, diagnostic_metrics).
    """
    X = raw_scores.reshape(-1, 1)
    y = y_true.astype(int)

    # Fit Logistic Regression without regularization penalty (C very large)
    clf = LogisticRegression(C=100.0, solver="lbfgs", max_iter=1000)
    clf.fit(X, y)

    a = float(clf.coef_[0][0])
    b = float(clf.intercept_[0])

    # Calibrated probabilities
    cal_probs = clf.predict_proba(X)[:, 1]

    # Diagnostics
    brier_before = float(brier_score_loss(y, np.clip(raw_scores, 0.0, 1.0)))
    brier_after = float(brier_score_loss(y, cal_probs))
    
    # AUC check
    try:
        auc_before = float(roc_auc_score(y, raw_scores))
        auc_after = float(roc_auc_score(y, cal_probs))
    except Exception:
        auc_before = 0.5
        auc_after = 0.5

    # Enforce monotonicity: Platt scaling should preserve AUC
    is_monotonic = bool(auc_after >= auc_before - 1e-4)
    if not is_monotonic or a < 0:
        # If slope is negative or AUC degraded, keep identity scaling
        print(f"[ScoreCalibrator] Warning: Calibration for {detector_name} failed monotonicity or AUC check. Falling back to identity.")
        return 1.0, 0.0, {
            "brier_before": brier_before,
            "brier_after": brier_before,
            "auc_before": auc_before,
            "auc_after": auc_before,
            "status": "FALLBACK_IDENTITY"
        }

    return a, b, {
        "brier_before": round(brier_before, 4),
        "brier_after": round(brier_after, 4),
        "brier_improvement": round(brier_before - brier_after, 4),
        "auc_before": round(auc_before, 4),
        "auc_after": round(auc_after, 4),
        "status": "CALIBRATED"
    }
