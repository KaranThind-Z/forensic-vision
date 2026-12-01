"""
Test Suite for Phase 29 Explainability Features.
Tests:
1. API returns gradcam_url when XCEPTION_GRADCAM_ENABLED is True for image inputs.
2. API returns detector_contributions summing to approximately 1.0 (100%).
3. API returns ood_status correctly ('normal' vs 'unknown_synthesis').
4. Serving endpoint /api/results/forensic/{analysis_id}/gradcam.png serves valid PNGs.
5. Path traversal attacks are rejected with 400/403.
"""

import io
import cv2
import pytest
import numpy as np
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient

backend_dir = Path(__file__).resolve().parent.parent
from app.main import app
from app.core.config import settings
from app.schemas.analysis import AnalysisResponse, AuthenticityClassification


@pytest.fixture
def sample_image_bytes():
    """Generates valid 300x300 JPEG bytes for testing."""
    img = np.random.randint(50, 200, (300, 300, 3), dtype=np.uint8)
    # Add contrasting square
    img[50:150, 50:150] = [220, 30, 30]
    success, buffer = cv2.imencode(".jpg", img)
    assert success
    return buffer.tobytes()


def test_api_analyze_image_returns_gradcam_and_contributions(sample_image_bytes):
    """Verify image analysis generates gradcam_url, detector_contributions, and ood_status."""
    client = TestClient(app)
    response = client.post(
        "/api/analyze/image",
        files={"file": ("test_explainability.jpg", io.BytesIO(sample_image_bytes), "image/jpeg")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "gradcam_url" in data
    assert "detector_contributions" in data
    assert "ood_status" in data

    # Detector contributions sum to approximately 1.0
    contributions = data["detector_contributions"]
    assert isinstance(contributions, dict)
    assert "xception" in contributions
    assert "gend" in contributions
    assert "trufor" in contributions
    total_contribution = sum(contributions.values())
    assert abs(total_contribution - 1.0) < 1e-2

    # OOD status is valid string
    assert data["ood_status"] in ["normal", "unknown_synthesis"]

    # Grad-CAM URL is populated when enabled
    if settings.XCEPTION_GRADCAM_ENABLED and settings.XCEPTION_ENABLED:
        assert data["gradcam_url"] is not None
        assert "gradcam.png" in data["gradcam_url"]


def test_gradcam_disabled_via_config(sample_image_bytes, monkeypatch):
    """Verify that when XCEPTION_GRADCAM_ENABLED is False, gradcam_url is None."""
    monkeypatch.setattr(settings, "XCEPTION_GRADCAM_ENABLED", False)

    client = TestClient(app)
    response = client.post(
        "/api/analyze/image",
        files={"file": ("test_disabled_cam.jpg", io.BytesIO(sample_image_bytes), "image/jpeg")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data.get("gradcam_url") is None


def test_serve_gradcam_artifact(sample_image_bytes):
    """Verify /api/results/forensic/{analysis_id}/gradcam.png serves the generated heatmap."""
    client = TestClient(app)
    response = client.post(
        "/api/analyze/image",
        files={"file": ("test_artifact_serve.jpg", io.BytesIO(sample_image_bytes), "image/jpeg")}
    )
    assert response.status_code == 200
    data = response.json()
    gradcam_url = data.get("gradcam_url")

    if gradcam_url:
        artifact_res = client.get(gradcam_url)
        assert artifact_res.status_code == 200
        assert artifact_res.headers["content-type"] == "image/png"
        assert len(artifact_res.content) > 0


def test_artifact_path_traversal_protection():
    """Verify malicious traversal in artifact endpoint is strictly rejected."""
    client = TestClient(app)

    # Attempt directory traversal with ..
    res1 = client.get("/api/results/forensic/test_id/..%2F..%2Fetc%2Fpasswd")
    assert res1.status_code in [400, 403, 404]

    # Attempt unwhitelisted artifact name
    res2 = client.get("/api/results/forensic/test_id/malicious_payload.exe")
    assert res2.status_code == 400
