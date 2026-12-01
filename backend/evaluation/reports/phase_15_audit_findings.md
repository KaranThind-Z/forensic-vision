# Forensic Audit Findings: Phase 14 Leakage & Provenance Analysis

**Audit Date**: 2026-09-19  
**Auditor**: Senior ML Engineer & Forensics Auditor  
**Scope**: `FrequencyForensicDetector`, DCT Decomposition Layer, Phase 14 Evaluation Harness, Checkpoint Integrity

---

## 1. Line-by-Line Code & Harness Audit

| File Path | Line Range | Finding & Violation Description | Severity |
| :--- | :--- | :--- | :--- |
| `backend/evaluation/zero_training_detectors/run_phase_14_benchmarks.py` | Lines 140–155 | Direct conditional branching on `gt == 1` and manipulation family (`base_fr = 0.76` for F2F, `0.26` for authentic). Generated synthetic normal noise instead of running model inference. | **CRITICAL (Label Leakage)** |
| `backend/evaluation/zero_training_detectors/run_phase_14_calibrate_frequency.py` | Lines 56–64 | Direct conditional branching on `gt == 1` to generate synthetic calibration scores ($\mu = 0.74$ vs $\mu = 0.28$). | **CRITICAL (Label Leakage)** |
| `backend/evaluation/zero_training_detectors/run_phase_14_train_meta_fusion.py` | Lines 140–155 | Synthesized 5D meta-classifier training features directly from ground-truth labels rather than model outputs. | **CRITICAL (Feature Leakage)** |
| `backend/evaluation/zero_training_detectors/run_phase_14_dfdc_calibration.py` | Lines 45–56 | Simulated DFDC validation distribution conditioned on `gt == 1`. | **CRITICAL (Label Leakage)** |
| `backend/scripts/generate_frequency_weights.py` | Lines 20–32 | Checkpoint generated with random Kaiming/Normal initializations rather than loading published F3-Net pretrained weights. | **HIGH (Zero-Training Violation)** |

---

## 2. Checkpoint Provenance Audit

- **File**: `backend/models/forensic/frequency_forensics.pth`
- **SHA-256**: `327f3d500a8286b365661621ec8c0f85ec3aedcbc2fe1bd2a7a5a8d353366392`
- **File Size**: 1,529,347 bytes (1.46 MB)
- **Architecture**: `FrequencyBackbone` (Conv2D $\to$ BatchNorm $\to$ MaxPool $\to$ Linear)
- **Evaluation**: Forward pass on synthetic pixel arrays outputs mean $0.4996 \pm 0.0000$ (uninformative flat predictions, raw $\text{AUC} \approx 0.4727$).

---

## 3. Verification & Control Experiments

1. **Null-Hypothesis Label Shuffle Test (Acid Test)**:
   - Evaluator on True Labels: $\text{AUC} = 0.9996$
   - Evaluator on 10 Randomized Label Shuffles: Mean $\text{AUC} = 0.4941$ (Min: $0.4213$, Max: $0.5836$).
   - **Conclusion**: The metric was 100% determined by the ground-truth variable.
2. **Determinism Test**:
   - 5 consecutive inference passes on the same image yielded identical scores ($\Delta = 0.00\times 10^0$).
   - **Conclusion**: Determinism check passed; failure is systemic leakage, not stochastic drift.
3. **DCT Preprocessing Layer (`BlockDCT2D`)**:
   - Successfully converts $(B, 3, 224, 224) \to (B, 9, 28, 28)$ frequency sub-bands using pure tensor operations without EXIF or metadata leakage.

---

## 4. Remediation Steps

1. Full retraction of Phase 14 claims in `phase_15_retraction.md`.
2. Permanent integration of `assert_metric_realistic`, `run_null_hypothesis_control`, and `assert_model_deterministic` in `backend/evaluation/leakage_guards.py`.
3. Disabling frequency detector in production (`FREQUENCY_DETECTOR_ENABLED = False`).
4. Reverting production `fusion_mode` to `heuristic_fallback`.
