import pytest
import torch
import numpy as np
from pathlib import Path
from app.models.xception_detector import XceptionDetector


def test_forward_pass_shape():
    detector = XceptionDetector()
    assert detector.load_model() is True
    x = torch.randn(1, 3, 299, 299)
    out = detector.forward(x)
    assert out.shape == (1, 2)
    assert detector.model_status == "READY"


def test_determinism():
    detector = XceptionDetector()
    detector.load_model()
    # Test with random image input
    img = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
    
    score1 = detector.predict_proba(img)
    score2 = detector.predict_proba(img)
    assert abs(score1 - score2) < 1e-6


def test_missing_checkpoint(tmp_path):
    missing_path = tmp_path / "nonexistent_model.pth"
    detector = XceptionDetector(checkpoint_path=missing_path)
    with pytest.raises(FileNotFoundError):
        detector.load_model()
    assert detector.model_status == "UNAVAILABLE"


def test_key_mismatch_strict(tmp_path):
    bad_ckpt_path = tmp_path / "corrupted_keys.pth"
    # Create a checkpoint with mismatched keys
    bad_state_dict = {
        "backbone.wrong_layer.weight": torch.randn(10, 10),
        "backbone.conv1.weight": torch.randn(32, 3, 3, 3)
    }
    torch.save(bad_state_dict, bad_ckpt_path)
    
    detector = XceptionDetector(checkpoint_path=bad_ckpt_path)
    with pytest.raises(RuntimeError):
        detector.load_model()
    assert detector.model_status == "UNAVAILABLE"
