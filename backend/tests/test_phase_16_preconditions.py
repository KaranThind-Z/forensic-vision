"""
Test suite for Phase 16 preconditions: Leakage guardrails verification and clean production state telemetry.
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app
from evaluation.leakage_guards import (
    assert_metric_realistic,
    run_null_hypothesis_control,
    assert_model_deterministic,
    MetricSuspiciousError
)


def test_leakage_guards_functions_exist_and_functional():
    # 1. assert_metric_realistic
    assert callable(assert_metric_realistic)
    assert assert_metric_realistic(0.7510, "ffpp_c23", 200, 0.68, 0.82) is True
    with pytest.raises(MetricSuspiciousError):
        assert_metric_realistic(0.9998, "ffpp_c23", 200)

    # 2. run_null_hypothesis_control
    assert callable(run_null_hypothesis_control)

    # 3. assert_model_deterministic
    assert callable(assert_model_deterministic)
    assert assert_model_deterministic(lambda x: 0.42, 100, n_repeats=3) is True


def test_phase_16_production_state_preconditions():
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()

    assert data["fusion_mode"] in ["heuristic_fallback", "learned_meta_v3", "learned_meta_v3_with_ood_gating"], f"Expected heuristic_fallback or learned_meta_v3, got {data.get('fusion_mode')}"
    assert data["frequency_detector_loaded"] is False, f"Expected frequency_detector_loaded to be False, got {data.get('frequency_detector_loaded')}"

    assert data["frequency_detector_disabled_reason"] == "phase_15_leakage_audit", f"Unexpected reason: {data.get('frequency_detector_disabled_reason')}"
    assert data["frequency_detector_ok"] is False
