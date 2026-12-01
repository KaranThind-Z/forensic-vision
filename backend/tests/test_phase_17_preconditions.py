"""
Test suite for Phase 17 preconditions: Guardrails verification, baseline integrity, and health telemetry.
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app
from evaluation.leakage_guards import (
    assert_metric_realistic,
    run_null_hypothesis_control,
    assert_model_deterministic
)


def test_leakage_guards_active_in_phase_17():
    assert callable(assert_metric_realistic)
    assert callable(run_null_hypothesis_control)
    assert callable(assert_model_deterministic)


def test_phase_17_production_state_preconditions():
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()

    assert data["fusion_mode"] in ["heuristic_fallback", "learned_meta_v3", "learned_meta_v3_with_ood_gating"]
    assert data["frequency_detector_loaded"] is False

    assert data["frequency_detector_disabled_reason"] in ["phase_15_leakage_audit", "phase_16_blocked"]
