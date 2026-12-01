import pytest
from app.services.validation import ValidationService, MediaValidationError
from app.schemas.analysis import MediaType
import numpy as np
import cv2


def test_valid_image_quality(valid_image_bytes):
    """Test standard valid image quality inspection."""
    np_arr = np.frombuffer(valid_image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
    
    scannable, reason, meta = ValidationService.inspect_image_quality(
        img, len(valid_image_bytes), "sample.png"
    )
    
    assert scannable is True
    assert meta.width == 640
    assert meta.height == 480
    assert meta.channels == 3
    assert meta.quality_metrics.has_meaningful_content is True
    assert meta.quality_metrics.is_effectively_black is False
    assert meta.quality_metrics.is_effectively_white is False


def test_black_image_unscannable(black_image_bytes):
    """Test that a pure black image is marked unscannable."""
    np_arr = np.frombuffer(black_image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
    
    scannable, reason, meta = ValidationService.inspect_image_quality(
        img, len(black_image_bytes), "black.png"
    )
    
    assert scannable is False
    assert "black" in reason.lower()
    assert meta.quality_metrics.is_effectively_black is True


def test_white_image_unscannable(white_image_bytes):
    """Test that a pure white image is marked unscannable."""
    np_arr = np.frombuffer(white_image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
    
    scannable, reason, meta = ValidationService.inspect_image_quality(
        img, len(white_image_bytes), "white.png"
    )
    
    assert scannable is False
    assert "white" in reason.lower()
    assert meta.quality_metrics.is_effectively_white is True


def test_low_resolution_image_unscannable(low_resolution_image_bytes):
    """Test that sub-32x32 resolution image is marked unscannable."""
    np_arr = np.frombuffer(low_resolution_image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
    
    scannable, reason, meta = ValidationService.inspect_image_quality(
        img, len(low_resolution_image_bytes), "tiny.png"
    )
    
    assert scannable is False
    assert "resolution is too low" in reason.lower()


def test_invalid_extension_rejected():
    """Test that non-whitelisted extensions raise a validation error."""
    with pytest.raises(MediaValidationError) as exc:
        ValidationService.validate_file_extension("document.pdf", MediaType.IMAGE)
    assert exc.value.status_code == 400
    assert "unsupported image format" in exc.value.message.lower()


def test_empty_file_rejected():
    """Test that empty 0-byte file raises validation error."""
    with pytest.raises(MediaValidationError) as exc:
        ValidationService.validate_file_size(0, MediaType.IMAGE)
    assert exc.value.status_code == 400
    assert "empty" in exc.value.message.lower()


def test_corrupted_image_handling():
    """Test handling of None/undecodable image array."""
    scannable, reason, meta = ValidationService.inspect_image_quality(
        None, 100, "corrupt.png"
    )
    assert scannable is False
    assert "could not be decoded" in reason.lower()
    assert meta.quality_metrics.unscannable_reason_code == "REASON_CORRUPT"


def test_reason_codes_and_diagnostic_logging(tmp_path):
    """Verify reason codes are accurately set and logged to JSONL."""
    from app.services.validation import (
        REASON_TOO_SMALL,
        REASON_BLURRY,
        REASON_TOO_DARK,
        REASON_CORRUPT
    )
    from app.core.config import settings
    from datetime import datetime, timezone

    # 1. Test REASON_TOO_SMALL with 100x100 image (under 128px) with texture to avoid dark/low-var
    textured_small = np.random.randint(60, 180, (100, 100, 3), dtype=np.uint8)
    scannable, reason, meta = ValidationService.inspect_image_quality(
        textured_small, 5000, "sample_too_small.png"
    )
    assert scannable is False
    assert meta.quality_metrics.unscannable_reason_code == REASON_TOO_SMALL
    assert "128 pixels on one side" in reason

    # 2. Test REASON_BLURRY
    # Create smooth image with laplacian variance < 50
    smooth = np.zeros((300, 300, 3), dtype=np.uint8)
    for y in range(300):
        smooth[y, :] = int(60 + (y / 300.0) * 100)  # smooth gradient, mean ~110, var ~800, laplacian ~0
    scannable_b, reason_b, meta_b = ValidationService.inspect_image_quality(
        smooth, 10000, "sample_blurry.png"
    )
    assert scannable_b is False
    assert meta_b.quality_metrics.unscannable_reason_code == REASON_BLURRY
    assert "blurry" in reason_b.lower()

    # 3. Check JSONL log exists and has entries
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    log_file = settings.MONITORING_LOGS_DIR / f"validation_rejections_{date_str}.jsonl"
    assert log_file.exists()
    with open(log_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
        assert len(lines) > 0
        last_entry = lines[-1]
        assert "sample_blurry.png" in last_entry or "sample_too_small.png" in last_entry

