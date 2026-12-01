import pytest
import numpy as np
import torch
from evaluation.zero_training_detectors.video.ftcn_adapter import (
    align_face_to_canonical,
    CANONICAL_5_LANDMARKS_224,
    RepairedOfficialFTCN
)


def test_align_face_to_canonical():
    dummy_img = np.zeros((300, 300, 3), dtype=np.uint8)

    # Test with valid 5 landmarks
    landmarks = [
        [90.0, 100.0],
        [210.0, 100.0],
        [150.0, 160.0],
        [100.0, 220.0],
        [200.0, 220.0]
    ]
    aligned, ok = align_face_to_canonical(dummy_img, landmarks=landmarks, target_size=(224, 224))
    assert ok is True
    assert aligned.shape == (224, 224, 3)

    # Test fallback with None landmarks
    aligned_fallback, ok_fallback = align_face_to_canonical(dummy_img, landmarks=None, target_size=(224, 224))
    assert ok_fallback is False
    assert aligned_fallback.shape == (224, 224, 3)


def test_ftcn_repaired_forward():
    net = RepairedOfficialFTCN()
    net.eval()
    dummy_seq1 = torch.randn(1, 3, 32, 224, 224)
    dummy_seq2 = torch.randn(1, 3, 32, 224, 224)
    with torch.no_grad():
        logit1, prob1 = net(dummy_seq1)
        logit2, prob2 = net(dummy_seq2)

    assert logit1.shape == (1, 1)
    assert prob1.shape == (1, 1)
    assert not torch.isnan(logit1).any()
    assert not torch.isnan(prob1).any()
    assert 0.0 <= prob1.item() <= 1.0
    assert abs(logit1.item() - logit2.item()) > 1e-4
