import cv2
import numpy as np
import pytest

from app.services.image_service import ImageService


def test_preprocess_resizes_1080p_to_1024x576():
    """Verify that a 1920x1080 image is downscaled to 1024x576 with INTER_AREA."""
    img_1080p = np.zeros((1080, 1920, 3), dtype=np.uint8)
    resized, res_str = ImageService.preprocess_image_for_forensics(img_1080p, max_dim=1024)
    
    assert resized.shape == (576, 1024, 3)
    assert res_str == "1024x576"


def test_small_images_not_upscaled():
    """Verify that images smaller than max_dim are left at original resolution."""
    img_small = np.zeros((480, 640, 3), dtype=np.uint8)
    resized, res_str = ImageService.preprocess_image_for_forensics(img_small, max_dim=1024)
    
    assert resized.shape == (480, 640, 3)
    assert res_str == "640x480"


def test_aspect_ratio_preservation():
    """Verify aspect ratio is preserved across portrait, landscape, and square inputs."""
    # Portrait 1080x1920 -> 576x1024
    portrait = np.zeros((1920, 1080, 3), dtype=np.uint8)
    res_portrait, str_portrait = ImageService.preprocess_image_for_forensics(portrait, max_dim=1024)
    assert res_portrait.shape == (1024, 576, 3)
    assert str_portrait == "576x1024"
    assert abs((res_portrait.shape[1] / res_portrait.shape[0]) - (1080 / 1920)) < 0.01

    # Square 2000x2000 -> 1024x1024
    square = np.zeros((2000, 2000, 3), dtype=np.uint8)
    res_square, str_square = ImageService.preprocess_image_for_forensics(square, max_dim=1024)
    assert res_square.shape == (1024, 1024, 3)
    assert str_square == "1024x1024"


def test_original_image_not_mutated():
    """Verify that the original numpy array buffer is not modified in-place."""
    orig = np.ones((1080, 1920, 3), dtype=np.uint8) * 128
    orig_copy = orig.copy()
    
    resized, _ = ImageService.preprocess_image_for_forensics(orig, max_dim=1024)
    
    # Original shape and values must remain unchanged
    assert orig.shape == (1080, 1920, 3)
    assert np.array_equal(orig, orig_copy)
    assert resized.shape == (576, 1024, 3)
