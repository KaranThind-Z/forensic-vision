"""
Unit tests for Phase 27 Priority 5 OOD Gating & Monitoring Alerts.
Verifies alert triggering on OOD suspected synthesis and health API telemetry.
"""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

backend_dir = Path(__file__).resolve().parent.parent
from app.main import app
from app.monitoring.alert_manager import AlertManager


def test_ood_suspected_synthesis_alert_trigger():
    alert_mgr = AlertManager()
    
    # Trigger OOD alert: ood_score >= 0.70 AND fused_score <= 0.50
    alert = alert_mgr.evaluate_ood_alert(ood_score=0.85, fused_score=0.25, sample_id="test_gan_01")
    assert alert is not None
    assert alert.alert_type == "OOD_SUSPECTED_SYNTHESIS"
    assert alert.severity == "WARNING"
    assert alert.details["ood_adapter_score"] == 0.85
    assert alert.details["fused_score"] == 0.25

    # Should NOT trigger if fused_score > 0.50 (confident detection)
    no_alert = alert_mgr.evaluate_ood_alert(ood_score=0.85, fused_score=0.88, sample_id="test_gan_02")
    assert no_alert is None


def test_health_endpoint_exposes_ood_adapter_telemetry():
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200

    data = response.json()
    assert "ood_adapter_active" in data
    assert "ood_adapter_auc" in data
    assert "fusion_mode" in data
    assert data["ood_adapter_active"] is True
    assert isinstance(data["ood_adapter_auc"], (int, float))
