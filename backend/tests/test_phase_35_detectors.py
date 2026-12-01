import pytest
import numpy as np
import torch

from app.models.universal_fake_detect import UniversalFakeDetectAdapter
from app.models.efficientnet_detector import EfficientNetDetector
from app.models.wavelet_clip_detector import WaveletCLIPDetector


def test_universal_fake_detect_initialization_and_inference():
    adapter = UniversalFakeDetectAdapter.get_instance(device="cpu")
    assert adapter._is_loaded is True
    assert adapter.MODEL_NAME == "UniversalFakeDetect"

    # Dummy test image
    img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    prob = adapter.predict_proba(img)
    feat = adapter.extract_features(img)

    assert 0.0 <= prob <= 1.0
    assert feat is not None
    assert feat.shape == (768,)


def test_efficientnet_detector_initialization_and_inference():
    detector = EfficientNetDetector.get_instance(device="cpu")
    assert detector._is_loaded is True
    assert detector.MODEL_NAME == "EfficientNet-B4"

    img = np.random.randint(0, 255, (380, 380, 3), dtype=np.uint8)
    prob = detector.predict_proba(img)
    feat = detector.extract_features(img)

    assert 0.0 <= prob <= 1.0
    assert feat is not None
    assert len(feat.shape) == 1


def test_wavelet_clip_detector_initialization_and_inference():
    detector = WaveletCLIPDetector.get_instance(device="cpu")
    assert detector._is_loaded is True
    assert detector.MODEL_NAME == "Wavelet-CLIP"

    img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    prob = detector.predict_proba(img)
    feat = detector.extract_features(img)

    assert 0.0 <= prob <= 1.0
    assert feat is not None
    assert feat.shape == (832,)
