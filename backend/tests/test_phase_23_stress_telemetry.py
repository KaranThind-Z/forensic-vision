import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from app.main import app


def test_phase_23_health_stress_test_telemetry():
    """Verify that /api/health exposes Phase 23 stress testing status and version."""
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()

    assert "stress_test_status" in data
    assert data["stress_test_status"] in ["PASS", "DEGRADED", "FAIL", "READY_WITH_CAVEATS"]
    assert "stress_test_reason" in data
    assert len(data["stress_test_reason"]) > 0
    assert "stress_test_version" in data
    assert data["stress_test_version"] in ["phase_23", "phase_24"]


def test_phase_23_artifacts_and_summary_exist():
    """Verify that all Phase 23 JSON results and markdown reports exist on disk."""
    base_dir = Path(__file__).resolve().parent.parent
    
    summary_path = base_dir / "evaluation" / "results" / "phase_23_summary.json"
    assert summary_path.exists(), "phase_23_summary.json must exist"
    
    with open(summary_path, "r", encoding="utf-8") as f:
        summary_data = json.load(f)
    
    assert "compression_auc" in summary_data
    assert "resolution_auc" in summary_data
    assert "adversarial_auc" in summary_data
    assert "latency_image_p95_sec" in summary_data
    assert "latency_video_p95_sec" in summary_data
    assert "peak_vram_gb" in summary_data
    assert "edge_case_pass" in summary_data
    assert "calibration_ece" in summary_data
    assert "production_readiness" in summary_data
    assert "recommended_mitigations" in summary_data

    # Markdown reports
    reports_dir = base_dir / "evaluation" / "reports"
    expected_reports = [
        "phase_23_compression_robustness.md",
        "phase_23_resolution_robustness.md",
        "phase_23_adversarial_robustness.md",
        "phase_23_latency_profile.md",
        "phase_23_edge_cases.md",
        "phase_23_calibration_drift.md",
        "phase_23_production_readiness.md",
    ]
    for report_name in expected_reports:
        report_file = reports_dir / report_name
        assert report_file.exists(), f"Report {report_name} must exist"
