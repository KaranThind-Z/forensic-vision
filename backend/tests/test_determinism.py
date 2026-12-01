"""
Test suite for model inference determinism.
"""

import numpy as np
import pytest
import torch
from app.models.frequency_forensics import FrequencyForensicDetector, FrequencyBackbone
from evaluation.leakage_guards import assert_model_deterministic


def test_frequency_backbone_determinism():
    backbone = FrequencyBackbone(in_channels=9, hidden_dim=64)
    backbone.eval()

    sample_tensor = torch.randn(1, 3, 224, 224)

    def predict(t):
        with torch.no_grad():
            return float(torch.sigmoid(backbone(t)).squeeze().item())

    assert assert_model_deterministic(predict, sample_tensor, n_repeats=3) is True


def test_frequency_detector_raises_on_missing_checkpoint():
    FrequencyForensicDetector.reset_instance()
    detector = FrequencyForensicDetector(weights_path="models/forensic/non_existent_f3net.pth")
    with pytest.raises(FileNotFoundError):
        detector.load_model()
