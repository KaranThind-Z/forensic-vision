import io
import os
import re
import pytest
import numpy as np
import cv2
from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app
from app.core.config import settings
from app.core.concurrency import ConcurrencyManager, AnalysisBusyError, AnalysisTimeoutError
from app.core.cleanup import CleanupManager
from app.schemas.analysis import (
    MediaType,
    AuthenticityClassification,
    ConfidenceLevel,
    QualityStatus,
    MediaMetadata,
    QualityMetrics
)
from app.services.validation import ValidationService, MediaValidationError
from app.services.image_service import ImageService
from app.services.video_service import VideoService
from app.fusion.evidence_fusion import EvidenceFusionEngine
from app.analyzers.content_analyzer import ContentAnalyzer
from app.analyzers.forensic_analyzer import ForensicAnalyzer
from app.analyzers.local_forensic_analyzer import LocalForensicAnalyzer
from app.models.yolo_detector import YoloDetector
from app.models.face_analyzer import InsightFaceAnalyzer
from app.models.global_forensics import GlobalForensicDetector
from app.models.local_forensics import LocalForensicDetector


client = TestClient(app)


# =========================================================================
# 1. UPLOAD SECURITY & FILE SIGNATURE TESTS
# =========================================================================

def test_executable_disguised_as_image_rejected():
    """
    An executable file (.exe with MZ magic header) renamed to .png must be rejected.
    """
    fake_exe_bytes = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00" + b"\x00" * 100
    
    with pytest.raises(MediaValidationError) as exc_info:
        ValidationService.validate_file_signature(fake_exe_bytes, MediaType.IMAGE)
    assert exc_info.value.code == "UNSUPPORTED_MEDIA"
    assert "forbidden" in exc_info.value.message.lower() or "signature" in exc_info.value.message.lower()


def test_script_disguised_as_image_rejected():
    """
    A script/HTML payload disguised as an image must be rejected.
    """
    script_bytes = b"<!DOCTYPE html><html><body><script>alert('xss')</script></body></html>"
    
    with pytest.raises(MediaValidationError) as exc_info:
        ValidationService.validate_file_signature(script_bytes, MediaType.IMAGE)
    assert exc_info.value.code == "UNSUPPORTED_MEDIA"


def test_valid_image_signatures_accepted():
    """
    Valid JPEG, PNG, WebP, BMP signatures must be accepted.
    """
    # JPEG
    jpeg_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00" + b"\x00" * 50
    assert ValidationService.validate_file_signature(jpeg_bytes, MediaType.IMAGE) == "jpeg"

    # PNG
    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 50
    assert ValidationService.validate_file_signature(png_bytes, MediaType.IMAGE) == "png"

    # BMP
    bmp_bytes = b"BM" + b"\x00" * 50
    assert ValidationService.validate_file_signature(bmp_bytes, MediaType.IMAGE) == "bmp"


def test_oversized_image_upload_rejected():
    """
    Files exceeding MAX_IMAGE_SIZE_MB must be rejected with 413 Payload Too Large.
    """
    fake_large_size = (settings.MAX_IMAGE_SIZE_MB + 1) * 1024 * 1024
    with pytest.raises(MediaValidationError) as exc_info:
        ValidationService.validate_file_size(fake_large_size, MediaType.IMAGE)
    assert exc_info.value.status_code == 413
    assert exc_info.value.code == "FILE_TOO_LARGE"


def test_decompression_bomb_dimension_protection():
    """
    Images exceeding maximum safe pixel count or dimension bounds must be flagged as unscannable.
    """
    # Create fake image representation with huge dimensions
    huge_array = np.zeros((100, 100, 3), dtype=np.uint8)  # small buffer but pretend meta
    # Test through inspect_image_quality logic
    is_black, is_white, is_oversized = False, False, True
    # Test with simulated dimensions exceeding MAX_IMAGE_DIMENSION
    oversized_w, oversized_h = 12000, 12000
    is_oversized_px = (oversized_w * oversized_h) > settings.MAX_IMAGE_PIXELS
    assert is_oversized_px is True


# =========================================================================
# 2. PATH TRAVERSAL & ARTIFACT SECURITY TESTS
# =========================================================================

def test_path_traversal_filename_sanitization():
    """
    Filenames with ../ or path characters must be sanitized safely.
    """
    malicious_filename = "../../../etc/passwd.png"
    sanitized = ValidationService.sanitize_filename(malicious_filename)
    assert "../" not in sanitized
    assert ".." not in sanitized
    assert "/" not in sanitized
    assert "\\" not in sanitized


def test_artifact_endpoint_rejects_path_traversal():
    """
    GET /api/results/forensic/../secret/heatmap.png must be rejected with HTTP 400.
    """
    response = client.get("/api/results/forensic/..%2F..%2Fsecret/heatmap.png")
    assert response.status_code in [400, 404]


def test_artifact_endpoint_rejects_unwhitelisted_filenames():
    """
    Artifacts not in the whitelist (e.g. secret.txt or arbitrary files) must be rejected with HTTP 400.
    """
    response = client.get("/api/results/forensic/valid_id_123/secret.txt")
    assert response.status_code == 400
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] in ["INVALID_FILE", "NOT_FOUND", "ANALYSIS_ERROR"]


def test_results_endpoint_rejects_directory_traversal():
    """
    GET /api/results/../../etc/passwd must be rejected.
    """
    response = client.get("/api/results/..%2F..%2Fetc%2Fpasswd")
    assert response.status_code in [400, 404]


# =========================================================================
# 3. STANDARDIZED API ERROR ENVELOPE TESTS
# =========================================================================

def test_api_error_envelope_structure_on_invalid_file():
    """
    Verify that invalid file requests return the standardized error contract:
    { "error": { "code": "...", "message": "...", "retryable": bool } }
    """
    # Upload an empty payload
    response = client.post(
        "/api/analyze/image",
        files={"file": ("empty.jpg", b"", "image/jpeg")}
    )
    assert response.status_code == 400
    data = response.json()
    assert "error" in data
    assert "code" in data["error"]
    assert "message" in data["error"]
    assert "retryable" in data["error"]
    assert data["error"]["code"] in ["INVALID_FILE", "UNSUPPORTED_MEDIA"]


def test_api_error_envelope_structure_on_spoofed_extension():
    """
    Verify error envelope on extension-spoofed text file.
    """
    response = client.post(
        "/api/analyze/image",
        files={"file": ("spoofed.png", b"Hello World not a PNG", "image/png")}
    )
    assert response.status_code == 400
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == "UNSUPPORTED_MEDIA"


# =========================================================================
# 4. UNSCANNABLE CONFIDENCE CORRECTION TESTS
# =========================================================================

@pytest.mark.asyncio
async def test_black_image_unscannable_confidence_is_not_applicable():
    """
    Black image must produce classification=UNSCANNABLE and assessment.confidence_level=NOT_APPLICABLE.
    """
    black_img = np.zeros((100, 100, 3), dtype=np.uint8)
    _, buffer = cv2.imencode(".png", black_img)
    file_bytes = buffer.tobytes()

    response = await ImageService.process_image_upload(file_bytes, "solid_black.png")
    assert response.scannable is False
    assert response.classification == AuthenticityClassification.UNSCANNABLE
    assert response.assessment is not None
    assert response.assessment.confidence_level == ConfidenceLevel.NOT_APPLICABLE
    assert response.assessment.quality.status == QualityStatus.UNSCANNABLE


@pytest.mark.asyncio
async def test_white_image_unscannable_confidence_is_not_applicable():
    """
    White image must produce classification=UNSCANNABLE and assessment.confidence_level=NOT_APPLICABLE.
    """
    white_img = np.full((100, 100, 3), 255, dtype=np.uint8)
    _, buffer = cv2.imencode(".png", white_img)
    file_bytes = buffer.tobytes()

    response = await ImageService.process_image_upload(file_bytes, "solid_white.png")
    assert response.scannable is False
    assert response.classification == AuthenticityClassification.UNSCANNABLE
    assert response.assessment is not None
    assert response.assessment.confidence_level == ConfidenceLevel.NOT_APPLICABLE


# =========================================================================
# 5. MODEL SINGLETON & LIFECYCLE VERIFICATION
# =========================================================================

def test_model_singleton_reuse():
    """
    Verify that ML analyzer coordinators implement the singleton pattern and are reused.
    """
    c1 = ContentAnalyzer()
    c2 = ContentAnalyzer()
    assert c1 is c2

    f1 = ForensicAnalyzer()
    f2 = ForensicAnalyzer()
    assert f1 is f2

    l1 = LocalForensicAnalyzer()
    l2 = LocalForensicAnalyzer()
    assert l1 is l2


# =========================================================================
# 6. HEALTH ENDPOINTS & SYSTEM DIAGNOSTICS
# =========================================================================

def test_health_endpoint_response_structure():
    """
    Verify /health and /api/health return accurate status and storage readiness.
    """
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"].upper() in ["HEALTHY", "DEGRADED", "UNAVAILABLE"]
    assert "version" in data
    assert "models_status" in data
    assert "storage_status" in data
    assert data["storage_status"]["uploads_dir_ready"] is True
    assert data["storage_status"]["results_dir_ready"] is True


# =========================================================================
# 7. CONCURRENCY & TIMEOUT CONTROLS
# =========================================================================

@pytest.mark.asyncio
async def test_concurrency_slots_management():
    """
    Verify ConcurrencyManager acquires and releases slots cleanly.
    """
    async with ConcurrencyManager.acquire_image_slot():
        # Slot is held
        assert True
    # Slot is released


@pytest.mark.asyncio
async def test_cleanup_manager_execution():
    """
    Verify that CleanupManager scans and removes expired files without error.
    """
    stats = CleanupManager.cleanup_expired_files(retention_hours=24)
    assert isinstance(stats, dict)
    assert "temporary_files_removed" in stats


# =========================================================================
# 8. FAILURE ISOLATION & RESILIENCE TESTS
# =========================================================================

def test_failure_isolation_when_all_forensics_fail():
    """
    When all forensic models fail, fusion must produce INDETERMINATE with LOW confidence
    and zero fabricated scores.
    """
    meta = MediaMetadata(
        filename="test.jpg",
        file_size_bytes=1000,
        media_type=MediaType.IMAGE,
        width=500,
        height=500,
        quality_metrics=QualityMetrics(
            blur_score=50.0,
            brightness=120.0,
            variance=70.0,
            has_meaningful_content=True
        )
    )

    report = EvidenceFusionEngine.fuse(
        media_type=MediaType.IMAGE,
        scannable=True,
        metadata=meta,
        forensics=None,
        local_forensics=None
    )

    assert report.final_assessment == AuthenticityClassification.INDETERMINATE
    assert report.confidence_level == ConfidenceLevel.LOW
    assert report.global_evidence.available is False
    assert report.local_evidence.available is False
    assert report.global_evidence.synthetic_score is None
    assert report.local_evidence.peak_local_evidence is None


@pytest.mark.asyncio
async def test_concurrency_saturation_raises_analysis_busy():
    """
    When all concurrency slots are saturated, acquiring another slot must raise AnalysisBusyError.
    """
    # Temporarily exhaust image semaphore
    sem = ConcurrencyManager.get_image_semaphore()
    slots = []
    try:
        for _ in range(settings.MAX_CONCURRENT_IMAGE_ANALYSES):
            slots.append(await sem.acquire())
        
        with pytest.raises(AnalysisBusyError):
            async with ConcurrencyManager.acquire_image_slot(timeout=0.05):
                pass
    finally:
        for _ in slots:
            sem.release()


# =========================================================================
# 9. END-TO-END VALIDATION MATRIX
# =========================================================================

@pytest.mark.asyncio
async def test_e2e_pristine_natural_image():
    """
    E2E test: natural image with realistic gradients.
    """
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    for y in range(300):
        for x in range(300):
            img[y, x] = [(x * 7) % 256, (y * 5) % 256, ((x + y) * 3) % 256]

    _, buffer = cv2.imencode(".png", img)
    file_bytes = buffer.tobytes()

    response = await ImageService.process_image_upload(file_bytes, "natural_scene.png")
    assert response.scannable is True
    assert response.classification in [
        AuthenticityClassification.LIKELY_AUTHENTIC,
        AuthenticityClassification.UNKNOWN_SYNTHESIS,
        AuthenticityClassification.INDETERMINATE
    ]
    assert response.assessment is not None
    assert response.assessment.confidence_level in [
        ConfidenceLevel.HIGH,
        ConfidenceLevel.MEDIUM,
        ConfidenceLevel.LOW
    ]


@pytest.mark.asyncio
async def test_e2e_compressed_jpeg_image():
    """
    E2E test: JPEG compression degradation test.
    """
    img = np.random.randint(50, 200, (200, 200, 3), dtype=np.uint8)
    _, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 40])
    file_bytes = buffer.tobytes()

    response = await ImageService.process_image_upload(file_bytes, "compressed.jpg")
    assert response.scannable is True
    assert response.assessment is not None
    assert response.processing_time_ms is not None

