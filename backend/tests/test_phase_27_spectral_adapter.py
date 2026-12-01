"""
Unit tests for Phase 27 Priority 1 Spectral Adapter.
Verifies BlockDCT2D feature extraction, spectral CSV schema, and null controls.
"""

import csv
from pathlib import Path
import numpy as np
import pytest
import torch

backend_dir = Path(__file__).resolve().parent.parent
from app.models.frequency_forensics import BlockDCT2D


def test_block_dct_2d_output_dimensions():
    block_dct = BlockDCT2D(block_size=8)
    dummy_input = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        output = block_dct(dummy_input)

    # 3 sub-bands per channel = 9 channels, spatial dim = 224//8 = 28
    assert output.shape == (2, 9, 28, 28)
    assert not torch.isnan(output).any()


def test_phase_27_spectral_features_csv_integrity():
    csv_path = backend_dir / "evaluation" / "results" / "phase_27_features_spectral.csv"
    assert csv_path.exists(), f"Spectral features CSV missing: {csv_path}"

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    assert len(reader) == 100, f"Expected 100 samples, found {len(reader)}"

    required_cols = [
        "sample_id", "label", "ground_truth", "split", "generator_family",
        "dct_low_energy", "dct_mid_energy", "dct_high_energy",
        "dct_high_low_ratio", "dct_mid_low_ratio",
        "fft_high_fraction", "fft_spectral_slope", "spectral_score"
    ]
    for col in required_cols:
        assert col in reader[0], f"Column '{col}' missing from spectral feature matrix"

    for r in reader:
        for metric in ["dct_high_low_ratio", "fft_spectral_slope", "spectral_score"]:
            val = float(r[metric])
            assert not np.isnan(val), f"NaN in {metric} for sample {r['sample_id']}"
