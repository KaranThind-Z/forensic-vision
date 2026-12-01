import pytest
import numpy as np
from app.fusion.score_calibrators import ScoreCalibrator, fit_platt_scaling


def test_score_calibrator_monotonicity():
    calibrator = ScoreCalibrator()
    raw_scores = np.linspace(0.0, 1.0, 100)
    for det in ["gend", "univfd", "trufor", "ftcn"]:
        calibrated = [calibrator.calibrate(det, s) for s in raw_scores]
        assert all(calibrated[i] <= calibrated[i+1] for i in range(len(calibrated)-1))
        assert all(0.0 <= c <= 1.0 for c in calibrated)


def test_fit_platt_scaling_brier_and_auc_preservation():
    np.random.seed(42)
    y_true = np.array([0]*50 + [1]*50)
    # Synthetic raw scores with positive correlation
    raw_scores = np.concatenate([
        np.random.uniform(0.1, 0.4, 50),
        np.random.uniform(0.3, 0.9, 50)
    ])

    a, b, diag = fit_platt_scaling(raw_scores, y_true, "test_detector")
    assert a > 0
    assert diag["auc_after"] >= diag["auc_before"] - 1e-4
    assert diag["brier_after"] <= diag["brier_before"] + 1e-4
