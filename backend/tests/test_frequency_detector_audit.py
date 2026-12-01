"""
Test suite for frequency detector null-hypothesis and noise-only audit tests.
"""

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score
from app.models.frequency_forensics import FrequencyBackbone


def test_frequency_detector_noise_only_auc():
    torch.manual_seed(42)
    np.random.seed(42)
    backbone = FrequencyBackbone(in_channels=9, hidden_dim=64)
    backbone.eval()

    n = 40
    y_true = np.array([0]*20 + [1]*20, dtype=int)
    scores = []

    for _ in range(n):
        noise_tensor = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            score = float(torch.sigmoid(backbone(noise_tensor)).squeeze().item())
        scores.append(score)

    scores = np.array(scores)
    noise_auc = roc_auc_score(y_true, scores)
    # Pure noise must not achieve high predictive accuracy
    assert noise_auc < 0.65, f"Noise-only AUC ({noise_auc:.4f}) is suspiciously elevated!"


def test_frequency_detector_random_label_auc():
    torch.manual_seed(14)
    np.random.seed(14)
    backbone = FrequencyBackbone(in_channels=9, hidden_dim=64)
    backbone.eval()
    n = 40
    y_shuffled = np.random.permutation(np.array([0]*20 + [1]*20, dtype=int))
    scores = []

    for _ in range(n):
        img_tensor = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            score = float(torch.sigmoid(backbone(img_tensor)).squeeze().item())
        scores.append(score)

    scores = np.array(scores)
    random_auc = roc_auc_score(y_shuffled, scores)
    assert random_auc < 0.65, f"Random-label AUC ({random_auc:.4f}) is elevated!"
