import pytest
from fastapi.testclient import TestClient
from app.main import app


def test_health_endpoint_exposes_monitoring_telemetry():
    """Verify that /api/health exposes monitoring_status and alert telemetry."""
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()

    assert "monitoring_status" in data
    assert data["monitoring_status"] in ["HEALTHY", "WARNING", "CRITICAL"]
    assert "active_alerts_count" in data
    assert isinstance(data["active_alerts_count"], int)
    assert "last_drift_check_utc" in data
