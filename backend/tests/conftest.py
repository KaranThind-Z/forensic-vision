import io
import os
import pytest
import numpy as np
import cv2
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="session")
def client():
    return TestClient(app)


@pytest.fixture
def valid_image_bytes() -> bytes:
    """Generates a standard 640x480 RGB test image with rich visual features."""
    arr = np.zeros((480, 640, 3), dtype=np.uint8)
    # Add gradients and patterns
    for y in range(480):
        for x in range(640):
            arr[y, x] = [int((x / 640) * 255), int((y / 480) * 255), 128]
    # Draw geometric shapes for variance
    cv2.rectangle(arr, (100, 100), (300, 300), (255, 0, 0), -1)
    cv2.circle(arr, (400, 240), 80, (0, 255, 0), -1)
    cv2.putText(arr, "FORENSIC TEST", (150, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    
    success, encoded = cv2.imencode(".png", arr)
    assert success
    return encoded.tobytes()


@pytest.fixture
def black_image_bytes() -> bytes:
    """Generates a completely solid black 200x200 image."""
    arr = np.zeros((200, 200, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".png", arr)
    assert success
    return encoded.tobytes()


@pytest.fixture
def white_image_bytes() -> bytes:
    """Generates a completely solid white 200x200 image."""
    arr = np.full((200, 200, 3), 255, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", arr)
    assert success
    return encoded.tobytes()


@pytest.fixture
def low_resolution_image_bytes() -> bytes:
    """Generates a 16x16 image (below 32x32 threshold)."""
    arr = np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".png", arr)
    assert success
    return encoded.tobytes()


@pytest.fixture
def corrupt_image_bytes() -> bytes:
    """Returns random non-image bytes."""
    return b"NOT_A_VALID_IMAGE_FILE_HEADER_BINARY_CORRUPTION\x00\xFF\xAA\xBB"


@pytest.fixture
def valid_video_bytes(tmp_path) -> bytes:
    """Generates a short synthetic 2-second valid MP4 video."""
    video_file = tmp_path / "valid_test.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_file), fourcc, 10.0, (320, 240))
    
    for i in range(20):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.circle(frame, (50 + i * 10, 120), 30, (0, 255, 255), -1)
        cv2.putText(frame, f"Frame {i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        out.write(frame)
    
    out.release()
    
    with open(video_file, "rb") as f:
        return f.read()


@pytest.fixture
def corrupt_video_bytes() -> bytes:
    """Returns invalid/corrupt video stream bytes with valid container header."""
    return b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x01\x02\x03\xff\xfe\xfd\xfc"
