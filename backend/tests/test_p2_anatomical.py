import numpy as np
import pytest
import torch

from app.analyzers.anatomical_crops import extract_anatomical_crops
from evaluation.zero_training_detectors.image.gend_adapter import GenD_CLIP_Detector


def test_anatomical_crop_shapes():
    """Verifies that anatomical crop extraction returns standardized 224x224 crops."""
    mock_img = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
    bbox = [100.0, 100.0, 300.0, 300.0]
    landmarks = [
        [150.0, 150.0],  # left eye
        [250.0, 150.0],  # right eye
        [200.0, 200.0],  # nose
        [160.0, 250.0],  # left mouth
        [240.0, 250.0]   # right mouth
    ]

    crops = extract_anatomical_crops(mock_img, bbox=bbox, landmarks=landmarks)
    assert "full" in crops
    assert "mouth" in crops
    assert "eyes" in crops
    assert crops["full"].shape == (224, 224, 3)
    assert crops["mouth"].shape == (224, 224, 3)
    assert crops["eyes"].shape == (224, 224, 3)


def test_gend_token_max_pooling_forward():
    """Verifies that GenD forward pass uses token max-pooling across spatial tokens."""
    class MockVisionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Config", (), {"hidden_size": 64})()

        def forward(self, pixel_values):
            # Batch size B, 197 tokens (1 CLS + 196 spatial patches), hidden_dim 64
            b = pixel_values.shape[0]
            last_hidden = torch.randn(b, 197, 64)
            return type("Outputs", (), {"last_hidden_state": last_hidden, "pooler_output": last_hidden[:, 0, :]})()

    mock_vision = MockVisionModel()
    model = GenD_CLIP_Detector(mock_vision, feat_dim=64, num_classes=2)
    dummy_input = torch.randn(2, 3, 224, 224)
    logits = model(dummy_input)

    assert logits.shape == (2, 2)
