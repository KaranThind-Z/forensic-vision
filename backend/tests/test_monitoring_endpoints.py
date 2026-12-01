import pytest
from fastapi.testclient import TestClient
from app.main import app


def test_get_monitoring_rolling_endpoint():
    """Verify that GET /api/monitoring/rolling returns 200 with expected schema."""
    client = TestClient(app)
    response = client.get("/api/monitoring/rolling?window=24h")
    assert response.status_code == 200
    data = response.json()

    assert "window" in data
    assert data["window"] == "24h"
    assert "score_distribution" in data
    assert "verdict_distribution" in data
    assert "latency_distribution" in data
    assert "error_rate" in data
    assert "detection_rate_stability_delta" in data
    assert data["status"] in ["HEALTHY", "DEGRADED", "CRITICAL"]


def test_get_monitoring_alerts_endpoint():
    """Verify that GET /api/monitoring/alerts returns 200 with list of alerts."""
    client = TestClient(app)
    response = client.get("/api/monitoring/alerts")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)


def test_post_monitoring_feedback_endpoint():
    """Verify that POST /api/monitoring/feedback creates a feedback record."""
    client = TestClient(app)
    payload = {
        "analysis_id": "test_feedback_123",
        "user_label": "correct",
        "comments": "Accurate prediction."
    }
    response = client.post("/api/monitoring/feedback", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert data["analysis_id"] == "test_feedback_123"
    assert data["user_label"] == "correct"
    assert "feedback_id" in data


def test_get_monitoring_dashboard_endpoint():
    """Verify that GET /api/monitoring/dashboard returns comprehensive status."""
    client = TestClient(app)
    response = client.get("/api/monitoring/dashboard")
    assert response.status_code == 200
    data = response.json()

    assert "status" in data
    assert "current_24h_metrics" in data
    assert "drift_status" in data
    assert "active_alerts" in data
    assert "feedback_sample_count" in data
