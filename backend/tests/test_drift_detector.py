import numpy as np
import pytest
from app.monitoring.drift_detector import DriftDetector
from app.monitoring.alert_manager import AlertManager


def test_drift_detector_stable_distribution():
    """Verify that identical/similar distributions yield PSI < 0.10 and no drift."""
    np.random.seed(42)
    baseline = np.random.normal(0.5, 0.1, size=500).clip(0, 1)
    current = np.random.normal(0.5, 0.1, size=500).clip(0, 1)

    detector = DriftDetector()
    psi_res = detector.calculate_psi(baseline, current)
    ks_res = detector.calculate_ks_test(baseline, current)

    assert psi_res.psi_value < 0.10
    assert psi_res.verdict == "STABLE"
    assert psi_res.is_drift is False
    assert ks_res.is_drift is False


def test_drift_detector_shifted_distribution_and_alert():
    """Verify that a significant distribution shift (+0.20 mean shift) causes PSI > 0.25 and triggers alert."""
    np.random.seed(42)
    baseline = np.random.normal(0.4, 0.08, size=500).clip(0, 1)
    current = np.random.normal(0.7, 0.08, size=500).clip(0, 1)  # +0.30 mean shift

    detector = DriftDetector()
    psi_res = detector.calculate_psi(baseline, current)
    ks_res = detector.calculate_ks_test(baseline, current)

    assert psi_res.psi_value > 0.25
    assert psi_res.verdict == "SIGNIFICANT"
    assert psi_res.is_drift is True
    assert ks_res.is_drift is True
    assert ks_res.p_value < 0.01

    # End-to-end drift report evaluation
    base_events = [{"final_score": float(s), "file_size_bytes": 1000} for s in baseline]
    curr_events = [{"final_score": float(s), "file_size_bytes": 1000} for s in current]
    
    report = detector.evaluate_drift(base_events, curr_events)
    assert report.overall_drift_detected is True
    assert report.verdict in ["CRITICAL_DRIFT", "MODERATE_DRIFT"]

    # Assert AlertManager triggers alert
    alert_mgr = AlertManager()
    alerts = alert_mgr.evaluate_rules(drift=report)
    assert len(alerts) > 0
    assert any(a.alert_type == "SCORE_DRIFT" for a in alerts)
