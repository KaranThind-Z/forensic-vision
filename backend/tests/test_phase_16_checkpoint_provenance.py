"""
Test suite for Phase 16 Checkpoint Provenance, Supply-Chain Integrity, and Anti-Simulation Controls.
"""

import os
import json
import pytest
from app.core.config import settings
from app.models.frequency_forensics import FrequencyForensicDetector


def test_frequency_detector_disabled_when_unverified():
    # When no verified official checkpoint with published SHA-256 is present, detector must be disabled
    assert settings.FREQUENCY_DETECTOR_ENABLED is False


def test_no_unverified_fake_weights_in_models_dir():
    fake_weights_path = os.path.join("models", "forensic", "frequency_forensics.pth")
    assert not os.path.exists(fake_weights_path), "Fake randomly initialized checkpoint was not purged!"


def test_detector_refuses_to_initialize_without_checkpoint():
    FrequencyForensicDetector.reset_instance()
    detector = FrequencyForensicDetector(weights_path="models/forensic/f3net_ffpp_best.pth")
    with pytest.raises(FileNotFoundError):
        detector.load_model()
    assert detector.is_loaded is False
