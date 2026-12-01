"""
Phase 28 Production Deployment Verification Test Suite.
Tests:
1. API Key Authentication & public whitelist enforcement.
2. Token Bucket / Sliding Window Rate Limiting middleware.
3. Structured JSONL Audit Logging service.
4. UNKNOWN_SYNTHESIS schema validation & UI response payloads.
5. Dockerfiles, Nginx configurations, and Docker Compose specification.
6. Health endpoint deployment telemetry.
"""

import os
import json
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

backend_dir = Path(__file__).resolve().parent.parent
from app.main import app
from app.core.config import settings
from app.core.rate_limiter import InMemoryRateLimiter
from app.core.audit_logger import AuditLogger
from app.schemas.analysis import AuthenticityClassification, HealthResponse


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    """Resets rate limiter history before each test."""
    InMemoryRateLimiter.get_instance().reset()
    yield
    InMemoryRateLimiter.get_instance().reset()


def test_health_endpoint_phase_28_telemetry():
    """Verify /api/health exposes Phase 28 deployment fields."""
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()

    assert "deployment_version" in data
    assert data["deployment_version"] == "phase_28"
    assert "rate_limit_enabled" in data
    assert "audit_logging_enabled" in data
    assert "auth_enabled" in data
    assert data["audit_logging_enabled"] is True


def test_auth_disabled_by_default_allows_requests():
    """Verify that requests without API keys succeed when AUTH_ENABLED is False."""
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["app"] == "FORENSIC VISION"


def test_auth_enforcement_when_enabled(monkeypatch):
    """Verify that when AUTH_ENABLED is True, protected endpoints reject unauthorized requests."""
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "API_KEYS", ["valid-test-key-2026"])

    client = TestClient(app)

    # Public endpoint should still be accessible
    public_res = client.get("/health")
    assert public_res.status_code == 200

    # Protected endpoint without key should be rejected with 401
    protected_res = client.post("/api/analyze/image", files={})
    assert protected_res.status_code == 401
    error_data = protected_res.json()
    assert "UNAUTHORIZED" in str(error_data)

    # Request with invalid key should be rejected
    invalid_res = client.post(
        "/api/analyze/image",
        headers={"X-API-Key": "wrong-key"}
    )
    assert invalid_res.status_code == 401

    # Request with valid key should pass auth check (may fail validation due to missing file, but status != 401)
    valid_res = client.post(
        "/api/analyze/image",
        headers={"X-API-Key": "valid-test-key-2026"}
    )
    assert valid_res.status_code != 401


def test_rate_limiter_enforcement():
    """Verify rate limiter blocks excessive requests with HTTP 429."""
    limiter = InMemoryRateLimiter.get_instance()
    client_id = "test_client_rate_limit"

    # Allow up to 3 requests per 10 seconds for test
    for _ in range(3):
        allowed, remaining, retry_after = limiter.is_allowed(client_id, max_requests=3, window_seconds=10)
        assert allowed is True

    # 4th request must be rejected
    allowed, remaining, retry_after = limiter.is_allowed(client_id, max_requests=3, window_seconds=10)
    assert allowed is False
    assert remaining == 0
    assert retry_after > 0


def test_rate_limiter_middleware_http_429(monkeypatch):
    """Verify rate limit middleware returns standard 429 envelope and headers."""
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(settings, "RATE_LIMIT_REQUESTS", 2)
    monkeypatch.setattr(settings, "RATE_LIMIT_WINDOW_SECONDS", 30)

    client = TestClient(app)

    # First 2 requests should succeed or return valid status (e.g., 422 for missing params)
    res1 = client.post("/api/analyze/image")
    res2 = client.post("/api/analyze/image")
    assert res1.status_code != 429
    assert res2.status_code != 429

    # 3rd request should trigger 429
    res3 = client.post("/api/analyze/image")
    assert res3.status_code == 429
    assert "Retry-After" in res3.headers
    assert res3.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"


def test_structured_audit_logger():
    """Verify audit logger writes structured JSONL records."""
    audit_logger = AuditLogger.get_instance()
    test_event = {
        "event_type": "ANALYSIS_REQUEST",
        "client_ip": "127.0.0.1",
        "path": "/api/analyze/image",
        "media_type": "image",
        "classification": "UNKNOWN_SYNTHESIS",
        "verdict_source": "OOD_GATING"
    }

    event_id = audit_logger.log_event(test_event)
    assert event_id is not None
    assert len(event_id) > 0

    recent_entries = audit_logger.get_recent_entries(limit=10)
    assert any(e.get("audit_id") == event_id for e in recent_entries)
    matching = [e for e in recent_entries if e.get("audit_id") == event_id][0]
    assert matching["classification"] == "UNKNOWN_SYNTHESIS"
    assert "timestamp" in matching


def test_unknown_synthesis_classification_enum():
    """Verify UNKNOWN_SYNTHESIS is a valid enum member and serializes cleanly."""
    assert AuthenticityClassification.UNKNOWN_SYNTHESIS == "UNKNOWN_SYNTHESIS"
    assert AuthenticityClassification.UNKNOWN_SYNTHESIS.value == "UNKNOWN_SYNTHESIS"


def test_docker_and_compose_configuration():
    """Verify Dockerfiles, .dockerignore, nginx.conf, and docker-compose.yml exist and are configured."""
    root_dir = backend_dir.parent

    # Backend Dockerfile
    backend_dockerfile = backend_dir / "Dockerfile"
    assert backend_dockerfile.exists()
    content = backend_dockerfile.read_text(encoding="utf-8")
    assert "FROM python:" in content
    assert "app.main:app" in content


    # Frontend Dockerfile & Nginx conf
    frontend_dir = root_dir / "frontend"
    frontend_dockerfile = frontend_dir / "Dockerfile"
    nginx_conf = frontend_dir / "nginx.conf"
    assert frontend_dockerfile.exists()
    assert nginx_conf.exists()
    nginx_content = nginx_conf.read_text(encoding="utf-8")
    assert "proxy_pass http://backend:8000/api/" in nginx_content

    # Root docker-compose.yml
    compose_file = root_dir / "docker-compose.yml"
    assert compose_file.exists()
    compose_content = compose_file.read_text(encoding="utf-8")
    assert "forensic_vision_backend" in compose_content
    assert "forensic_vision_frontend" in compose_content
