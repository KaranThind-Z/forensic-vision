import pytest
from fastapi.testclient import TestClient
from app.main import app


def test_health_endpoint_meta_fusion_fields():
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()

    assert "meta_fusion_loaded" in data
    assert isinstance(data["meta_fusion_loaded"], bool)
    assert "meta_fusion_cv_auc" in data
    assert data["meta_fusion_cv_auc"] >= 0.65
    assert "meta_fusion_features_count" in data
    assert data["meta_fusion_features_count"] >= 3
    assert "fusion_mode" in data
    assert data["fusion_mode"] in ["meta", "heuristic_fallback", "learned_meta_v3", "learned_meta_v3_with_ood_gating"]
    assert "leakage_audit_passed" in data
    assert data["leakage_audit_passed"] is True
    assert "xception_loaded" in data
    assert "xception_sha256" in data
    assert "meta_model_version" in data


def test_fusion_mode_is_heuristic_fallback_or_promoted_meta():
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["fusion_mode"] in ["meta", "heuristic_fallback", "learned_meta_v3", "learned_meta_v3_with_ood_gating"]
    if data.get("meta_heldout_auc") and data["meta_heldout_auc"] >= 0.78:
        assert data["fusion_mode"] in ["meta", "learned_meta_v3", "learned_meta_v3_with_ood_gating"]
    else:
        assert data["fusion_mode"] == "heuristic_fallback"

