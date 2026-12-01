import pytest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from app.core.config import settings


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (probs >= bin_lower) & (probs < bin_upper) if i < n_bins - 1 else (probs >= bin_lower) & (probs <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(labels[in_bin])
            avg_confidence_in_bin = np.mean(probs[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return float(ece)


def test_temperature_scaling_auc_and_ece():
    csv_path = settings.BASE_DIR / "backend" / "evaluation" / "results" / "phase_19_features_test.csv"
    assert csv_path.exists(), f"Calibration data not found at {csv_path}"

    df = pd.read_csv(csv_path)
    labels = df["label"].values
    probs = df["cal_gend"].values

    eps = 1e-7
    probs_clipped = np.clip(probs, eps, 1 - eps)
    logits = np.log(probs_clipped / (1 - probs_clipped))

    temp = settings.UNIVFD_TEMPERATURE
    assert 0.1 < temp < 2.0, f"Unreasonable temperature: {temp}"

    scaled_probs = 1.0 / (1.0 + np.exp(-logits / temp))

    auc_before = roc_auc_score(labels, probs)
    auc_after = roc_auc_score(labels, scaled_probs)
    # Temperature scaling is monotonic, AUC must be identical
    np.testing.assert_almost_equal(auc_before, auc_after, decimal=5)

    ece_before = compute_ece(probs, labels)
    ece_after = compute_ece(scaled_probs, labels)
    assert ece_after < ece_before, f"ECE did not improve: before={ece_before:.4f}, after={ece_after:.4f}"


def test_confidence_tiers_span_all_levels():
    csv_path = settings.BASE_DIR / "backend" / "evaluation" / "results" / "phase_19_features_test.csv"
    df = pd.read_csv(csv_path)
    probs = df["cal_gend"].values

    eps = 1e-7
    probs_clipped = np.clip(probs, eps, 1 - eps)
    logits = np.log(probs_clipped / (1 - probs_clipped))

    temp = settings.UNIVFD_TEMPERATURE
    scaled_probs = 1.0 / (1.0 + np.exp(-logits / temp))
    confs = np.maximum(scaled_probs, 1 - scaled_probs)

    low_count = int(np.sum(confs < 0.58))
    med_count = int(np.sum((confs >= 0.58) & (confs < 0.70)))
    high_count = int(np.sum(confs >= 0.70))

    assert low_count > 0, "No samples in LOW confidence tier"
    assert med_count > 0, "No samples in MEDIUM confidence tier"
    assert high_count > 0, "No samples in HIGH confidence tier"
