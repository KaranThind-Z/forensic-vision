import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from app.main import app


def test_phase_24_latency_results_meet_sla():
    """Verify that the recorded Phase 24 1080p image latency meets the 8.0s SLA."""
    backend_dir = Path(__file__).resolve().parent.parent
    results_path = backend_dir / "evaluation" / "results" / "phase_24_latency_results.json"
    
    assert results_path.exists(), "phase_24_latency_results.json must exist"
    
    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    p95_latency = data["image_latency"]["p95_sec"]
    assert p95_latency <= 8.0, f"p95 latency ({p95_latency}s) exceeds 8.0s SLA"
    assert data["acceptance_criteria"]["image_p95_le_8s"] is True
    assert data["acceptance_criteria"]["overall_pass"] is True


def test_phase_24_health_endpoint_ready_status():
    """Verify that /api/health exposes stress_test_status = 'PASS' with latency telemetry."""
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()

    assert data["stress_test_status"] == "PASS"
    assert data["stress_test_version"] == "phase_24"
    assert "image_latency_p95_sec" in data
    assert data["image_latency_p95_sec"] is not None
    assert data["image_latency_p95_sec"] <= 8.0
    assert data.get("preprocessing_max_dim") == 1024
