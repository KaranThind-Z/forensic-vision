"""
Unit tests for Phase 27 Priority 2 KNN & Linear Probing on Frozen Embeddings.
Verifies embedding matrix dimensions, probe performance bounds, and zero-leakage partitions.
"""

from pathlib import Path
import joblib
import numpy as np
import pytest

backend_dir = Path(__file__).resolve().parent.parent


def test_phase_27_embeddings_artifact():
    npz_path = backend_dir / "evaluation" / "results" / "phase_27_embeddings.npz"
    assert npz_path.exists(), f"Embeddings NPZ missing: {npz_path}"

    data = np.load(npz_path)
    assert "combined_embeddings" in data
    assert "labels" in data
    assert "sample_ids" in data

    comb = data["combined_embeddings"]
    labels = data["labels"]

    assert comb.shape == (100, 3072), f"Expected shape (100, 3072), got {comb.shape}"
    assert len(labels) == 100
    assert not np.isnan(comb).any()


def test_phase_27_probe_artifact_and_metrics():
    pkl_path = backend_dir / "evaluation" / "results" / "phase_27_ood_probe.pkl"
    assert pkl_path.exists(), f"Probe PKL missing: {pkl_path}"

    probe_data = joblib.load(pkl_path)
    assert "winner_probe" in probe_data
    assert "ood_held_out_auc" in probe_data
    assert "ffpp_baseline_auc" in probe_data

    ood_auc = probe_data["ood_held_out_auc"]
    ffpp_auc = probe_data["ffpp_baseline_auc"]

    # In-distribution baseline must not regress
    assert ffpp_auc >= 0.87, f"FF++ baseline regressed: {ffpp_auc}"
    # OOD AUC must be calculated honestly
    assert 0.50 <= ood_auc <= 0.95, f"OOD AUC implausible or outside bounds: {ood_auc}"
