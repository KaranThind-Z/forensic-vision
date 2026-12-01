import pytest
from io import BytesIO


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["app"] == "FORENSIC VISION"
    assert data["status"] == "operational"


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"].upper() in ["HEALTHY", "DEGRADED", "UNAVAILABLE"]
    assert "models_status" in data
    assert "yolo" in data["models_status"]
    assert "insightface" in data["models_status"]
    assert "global_forensics" in data["models_status"]


def test_api_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"].upper() in ["HEALTHY", "DEGRADED", "UNAVAILABLE"]


def test_health_live_endpoint(client):
    response = client.get("/health/live")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ALIVE"
    assert data["service"] == "FORENSIC VISION"


def test_api_health_live_endpoint(client):
    response = client.get("/api/health/live")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ALIVE"
    assert data["service"] == "FORENSIC VISION"
    assert "timestamp_utc" in data


def test_analyze_valid_image(client, valid_image_bytes):
    files = {"file": ("test_valid.png", valid_image_bytes, "image/png")}
    response = client.post("/api/analyze/image", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["media_type"] == "image"
    assert data["scannable"] is True
    assert data["classification"] in [
        "LIKELY_AUTHENTIC", "LIKELY_AI_GENERATED", "LIKELY_MANIPULATED", "UNKNOWN_SYNTHESIS", "INDETERMINATE",
        "PENDING_ANALYSIS", "PENDING_FORENSIC_ANALYSIS"
    ]
    assert data["metadata"]["width"] == 640
    assert data["metadata"]["height"] == 480
    assert "detections" in data
    assert "faces" in data
    assert "forensics" in data
    if data.get("annotated_image_url"):
        # Test result image endpoint
        res_file = client.get(data["annotated_image_url"])
        assert res_file.status_code == 200


def test_analyze_black_image(client, black_image_bytes):
    files = {"file": ("test_black.png", black_image_bytes, "image/png")}
    response = client.post("/api/analyze/image", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["media_type"] == "image"
    assert data["scannable"] is False
    assert data["classification"] == "UNSCANNABLE"
    assert len(data["detections"]) == 0
    assert "black" in data["message"].lower()


def test_analyze_image_invalid_extension(client, valid_image_bytes):
    files = {"file": ("test_doc.txt", valid_image_bytes, "text/plain")}
    response = client.post("/api/analyze/image", files=files)
    assert response.status_code == 400
    assert "unsupported image format" in response.json()["detail"].lower()


def test_analyze_valid_video(client, valid_video_bytes):
    files = {"file": ("test_valid.mp4", valid_video_bytes, "video/mp4")}
    response = client.post("/api/analyze/video", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["media_type"] == "video"
    assert data["scannable"] is True
    assert data["classification"] in [
        "LIKELY_AUTHENTIC", "LIKELY_AI_GENERATED", "LIKELY_MANIPULATED", "INDETERMINATE",
        "PENDING_ANALYSIS", "PENDING_FORENSIC_ANALYSIS"
    ]
    assert data["metadata"]["width"] == 320
    assert data["metadata"]["height"] == 240
    assert "video_frames" in data


def test_analyze_corrupt_video(client, corrupt_video_bytes):
    files = {"file": ("test_corrupt.mp4", corrupt_video_bytes, "video/mp4")}
    response = client.post("/api/analyze/video", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["scannable"] is False
    assert data["classification"] == "UNSCANNABLE"


def test_video_analysis_timeout_returns_user_friendly_error(client, valid_video_bytes, monkeypatch):
    import asyncio
    from app.core.config import settings
    orig_wait_for = asyncio.wait_for

    async def mock_routes_wait_for(coro, timeout):
        if timeout == settings.VIDEO_ANALYSIS_MAX_DURATION_SECONDS:
            raise asyncio.TimeoutError()
        return await orig_wait_for(coro, timeout)

    monkeypatch.setattr("app.api.routes.asyncio.wait_for", mock_routes_wait_for)

    files = {"file": ("test_slow.mp4", valid_video_bytes, "video/mp4")}
    response = client.post("/api/analyze/video", files=files)
    assert response.status_code == 504
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == "ANALYSIS_TIMEOUT"
    assert data["error"]["message"] == "Video processing took longer than the 15-minute limit. Try a shorter clip (under 30 seconds) or enable VIDEO_FAST_MODE."
    assert data["error"]["retryable"] is False
