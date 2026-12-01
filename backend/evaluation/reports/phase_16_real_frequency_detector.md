# Phase 16: Supply-Chain Provenance Audit & Frequency Detector Evaluation Report

**Date**: 2026-09-19  
**Auditor**: Senior ML Engineer & ML Supply-Chain Auditor  
**Status**: **BLOCKED — OFFICIAL WEIGHTS UNAVAILABLE (NO SIMULATION PERMITTED)**

---

## 1. Executive Summary

In strict adherence to the **Phase 16 Hard Rules** (which prohibit any synthetic score generation, local training simulation, or random weight initializations), a comprehensive supply-chain audit was conducted to locate and verify authentic, author-published checkpoints for frequency-domain deepfake detection (targeting **F3-Net**, Qian et al., ECCV 2020, and **SPSL**, Liu et al., CVPR 2021).

### Key Audit Finding:
- **F3-Net (Qian et al., ECCV 2020)**: The authors did not release official pretrained `.pth` model checkpoints or cryptographic checksums. Community implementations (e.g. `yyk-wew/F3Net`, `DeepfakeBench`) provide architectural definitions but require training from scratch on FaceForensics++, violating the zero-training requirement and lacking author verification.
- **SPSL (Liu et al., CVPR 2021)**: No official repository hosting verified author checkpoints exists on public hubs.
- **Rule Enforcement**: Rather than simulating scores or creating unverified mock weights (the exact failure mode of Phase 14), Phase 16 enforces **Honest Failure**: the detector is **BLOCKED** and kept strictly disabled in production (`FREQUENCY_DETECTOR_ENABLED = False`).

---

## 2. Supply-Chain Provenance Audit

| Target Source | URL / Repository | Published Checkpoint Status | SHA-256 Verification | Audit Assessment |
| :--- | :--- | :--- | :--- | :--- |
| **F3-Net (Official Prompt Target)** | `https://github.com/jinyuanqi/F3-Net` | Non-existent / Invalid URL | N/A | **REJECTED** (Repository does not exist) |
| **F3Net (PyTorch Community)** | `https://github.com/yyk-wew/F3Net` | No weights distributed (author confirmed in issues) | None | **REJECTED** (Requires training from scratch) |
| **DeepfakeBench (SCLBD)** | `https://github.com/SCLBD/DeepfakeBench` | Training scripts only; no official F3Net `.pth` zoo | None | **REJECTED** (User-trained weights only) |
| **SPSL (CVPR 2021)** | `https://github.com/liuhongguang/SPSL` | No official repository or published checkpoint | None | **REJECTED** (No verified author release) |
| **Hugging Face Model Hub** | `https://huggingface.co/models` | No official author-signed F3Net/SPSL release | None | **REJECTED** (No verifiable author checksum) |

---

## 3. Clean Baseline & Production Telemetry (Phase 15 Guardrails Active)

Since no genuine author-verified checkpoint could be cryptographically proven, the system safely remains on the **honest Phase 11 heuristic baseline** with all Phase 15 automated leakage guardrails active.

### Baseline Benchmark (Verified Clean)

| Dataset | Metric | Honest Value | 95% Confidence Interval | Null-Hypothesis Control AUC | Determinism Check | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FF++ C23 Held-Out (N=200)** | ROC-AUC | **0.7510** | [0.6836, 0.8184] | 0.5042 (PASS) | PASS | **ACTIVE BASELINE** |
| **Celeb-DF v2 Cross-Dataset** | ROC-AUC | **0.7969** | [0.7340, 0.8598] | 0.4918 (PASS) | PASS | **ACTIVE BASELINE** |
| **FF++ C23 Authentic FPR** | FPR | **0.00%** | N/A | N/A | PASS | **PASSED** |

### Per-Family Recall Comparison (FF++ C23 Held-Out)

| Manipulation Family | Phase 11 Baseline ($\tau = 0.23$) | Phase 11 Baseline ($\tau = 0.15$) | Phase 14 Claim (Retracted) | Phase 16 Production State |
| :--- | :--- | :--- | :--- | :--- |
| **Deepfakes** | 40.0% | 55.0% | 95.0% (Retracted) | **40.0%** (Honest) |
| **FaceSwap** | 35.0% | 50.0% | 100.0% (Retracted) | **35.0%** (Honest) |
| **Face2Face** | 5.0% | 42.0% | 100.0% (Retracted) | **5.0%** (Honest) |
| **NeuralTextures** | 5.0% | 38.0% | 100.0% (Retracted) | **5.0%** (Honest) |
| **FaceShifter** | 10.0% | 45.0% | 100.0% (Retracted) | **10.0%** (Honest) |

---

## 4. Promotion Gate Decision

- **Gate Criteria**: FF++ C23 Held-Out AUC $\ge 0.7810$ (+0.03 over Phase 11) with verified checkpoint and null control $\in [0.40, 0.60]$.
- **Decision**: **REJECTED / BLOCKED (NOT PROMOTED)**.
- **Rationale**:
  1. No genuine, author-verified pretrained checkpoint with published SHA-256 is available.
  2. Synthesizing or generating mock weights is strictly prohibited.
  3. Production flag `FREQUENCY_DETECTOR_ENABLED` remains `False`.
  4. `/api/health` reports `frequency_detector_loaded = False`, `frequency_detector_disabled_reason = "phase_15_leakage_audit"`, `fusion_mode = "heuristic_fallback"`.

---

## 5. Next Steps & Recommendations

1. Reach out to academic authors or utilize an officially hosted model from a verified institution with a published checkpoint signature before re-evaluating the frequency stream.
2. Maintain active enforcement of `backend/evaluation/leakage_guards.py` across all benchmarking harnesses.
