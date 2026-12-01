import pytest
from pathlib import Path
from app.services.validation import ValidationService, MediaValidationError
from app.schemas.analysis import MediaType


def test_valid_video_quality(valid_video_bytes, tmp_path):
    """Test valid video inspection with proper dimensions and frame rate."""
    temp_vid = tmp_path / "test_valid.mp4"
    with open(temp_vid, "wb") as f:
        f.write(valid_video_bytes)

    scannable, reason, meta = ValidationService.inspect_video_quality(
        temp_vid, len(valid_video_bytes), "test_valid.mp4"
    )

    assert scannable is True
    assert meta.width == 320
    assert meta.height == 240
    assert meta.fps is not None and meta.fps > 0
    assert meta.frame_count is not None and meta.frame_count > 0
    assert meta.duration_seconds is not None and meta.duration_seconds > 0


def test_corrupted_video_handling(corrupt_video_bytes, tmp_path):
    """Test that corrupted video file is marked unscannable."""
    temp_vid = tmp_path / "test_corrupt.mp4"
    with open(temp_vid, "wb") as f:
        f.write(corrupt_video_bytes)

    scannable, reason, meta = ValidationService.inspect_video_quality(
        temp_vid, len(corrupt_video_bytes), "test_corrupt.mp4"
    )

    assert scannable is False
    assert "could not be opened" in reason.lower() or "zero readable frames" in reason.lower() or "corrupted" in reason.lower()


def test_invalid_video_extension_rejected():
    """Test rejection of unsupported video extensions."""
    with pytest.raises(MediaValidationError) as exc:
        ValidationService.validate_file_extension("clip.exe", MediaType.VIDEO)
    assert exc.value.status_code == 400
    assert "unsupported video format" in exc.value.message.lower()


def test_empty_video_rejected():
    """Test rejection of 0-byte video."""
    with pytest.raises(MediaValidationError) as exc:
        ValidationService.validate_file_size(0, MediaType.VIDEO)
    assert exc.value.status_code == 400
