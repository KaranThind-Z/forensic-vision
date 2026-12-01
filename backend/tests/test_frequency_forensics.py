import os
import tempfile
import numpy as np
import pytest
import torch

from app.models.frequency_forensics import BlockDCT2D, FrequencyBackbone, FrequencyForensicDetector
from app.schemas.analysis import AuthenticityClassification, GlobalForensicResult


def test_dct_block_shape():
    """Validates that 2D DCT decomposition transforms (1, 3, 224, 224) into (1, 9, 28, 28)."""
    dct = BlockDCT2D(block_size=8)
    dummy_img = torch.randn(1, 3, 224, 224)
    out = dct(dummy_img)
    assert out.shape == (1, 9, 28, 28)


def test_frequency_backbone_forward():
    """Validates that frequency backbone produces a (1, 1) logit."""
    backbone = FrequencyBackbone(in_channels=9, hidden_dim=64)
    backbone.eval()
    dummy_img = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = backbone(dummy_img)
    assert out.shape == (2, 1)


def test_frequency_detector_inference_deterministic():
    """Validates deterministic output for a fixed synthetic image."""
    FrequencyForensicDetector.reset_instance()
    detector = FrequencyForensicDetector()
    if not os.path.exists(detector.weights_path):
        pytest.skip("Frequency checkpoint disabled per Phase 15 leakage audit")
    detector.load_model()
    assert detector.is_loaded is True

    # Fixed image
    np.random.seed(42)
    fake_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

    score_1 = detector.predict_score(fake_img)
    score_2 = detector.predict_score(fake_img)

    assert isinstance(score_1, float)
    assert 0.0 <= score_1 <= 1.0
    assert score_1 == pytest.approx(score_2, abs=1e-6)

    res = detector.analyze(fake_img)
    assert isinstance(res, GlobalForensicResult)
    assert res.available is True
    assert res.model_name == "FrequencyForensics"
    assert 0.0 <= res.synthetic_probability <= 1.0


def test_missing_checkpoint_raises_filenotfound():
    """Validates that a non-existent checkpoint path raises FileNotFoundError."""
    FrequencyForensicDetector.reset_instance()
    try:
        detector = FrequencyForensicDetector(weights_path="non_existent_weights.pth")
        with pytest.raises(FileNotFoundError):
            detector.load_model()
    finally:
        FrequencyForensicDetector.reset_instance()
