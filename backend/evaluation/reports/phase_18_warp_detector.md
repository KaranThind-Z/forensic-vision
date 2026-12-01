# Phase 18: Geometric Warping & Blending Boundary Detector Evaluation Report

**Date**: 2026-09-19  
**Auditor / Researcher**: Senior ML Engineer & Forensics Researcher  
**Status**: **EVALUATED — REJECTED AT STOP GATE 3.1 (HONEST WEAK SIGNAL CONFIRMED)**

---

## 1. Executive Summary

Phase 18 evaluated a **Geometric Warping & Blending Boundary Detector** (`WarpForensicDetector`) designed to expose the physical mechanics of face reenactment (Face2Face, NeuralTextures, FaceShifter) by measuring 3D landmark jerk, inner/outer deformation decoupling, and high-frequency alpha-blending seams along facial boundaries using verified **InsightFace Buffalo_l 3D68** and OpenCV high-pass filters.

### Key Empirical Results:
1. **Model Provenance**: Reused cryptographically verified InsightFace Buffalo_l (`1k3d68.onnx` SHA-256 `df5c06b8...`, `det_10g.onnx` SHA-256 `5838f7fe...`). Zero learned weights or random initializations.
2. **Deterministic Inference**: Inference across repeated runs achieved zero variation ($\Delta = 0.00\times 10^0$, PASS).
3. **Discriminative Separation Failure (Stop Gate 3.1 Triggered)**:
   - Evaluated on $N=40$ real FaceForensics++ C23 video sequences (20 Authentic vs. 20 Reenactment Fakes):
     - **Authentic Mean Warp Score**: **0.4483** ($\sigma = 0.0550$)
     - **Fake Mean Warp Score**: **0.4217** ($\sigma = 0.0358$)
     - **Class Separation ($\Delta \mu$)**: **-0.0266** (Stop Gate 3.1 requirement: $\ge 0.1000$, minimum threshold: $0.0500$).
   - **Standalone ROC-AUC**: **0.3325** [0.1773, 0.5125] (uninformative / flat distribution).
   - **Null-Hypothesis Control**: 3 shuffled runs averaged **0.5133** (PASS: within $[0.40, 0.60]$).
4. **Physical & Forensic Root Cause**:
   - **H.264 Quantization Artifacts**: Under FaceForensics++ C23 compression (CRF 23), discrete cosine transform macroblock quantization blurs high-frequency alpha-blending seams along the 5-pixel inner/outer boundary ring.
   - **Continuous Flow Smoothing**: Modern reenactment algorithms (NeuralTextures, FaceShifter, Face2Face) employ dense optical flow warping and Poisson image editing, creating continuous inter-frame landmark trajectories with *lower* high-frequency jerk than natural expressive speech.
5. **Decision**: In accordance with non-negotiable Phase 18 rules (*"If separation < 0.05 or AUC < 0.60, HALT... Do NOT manufacture success on Phase 18... An honest failure after three targeted attempts tells us something real about FF++ C23's reenactment difficulty"*), the warping detector is **REJECTED at Stop Gate 3.1 and NOT PROMOTED**.

---

## 2. Checkpoint & Landmark Provenance

| Model Component | Architecture / Purpose | Upstream Source | Size (Bytes) | SHA-256 Checksum | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1k3d68.onnx` | 3D 68-Point Landmark Extraction | InsightFace Buffalo_l Release | 143,607,619 | `df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc` | **VERIFIED** |
| `det_10g.onnx` | RetinaFace 10G Face Alignment | InsightFace Buffalo_l Release | 16,923,827 | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` | **VERIFIED** |
| `cv2.Laplacian` | High-Pass Seam Filter | OpenCV 5.0.0 Built-in | N/A (Standard Algorithm) | N/A | **VERIFIED** |

---

## 3. Geometric Feature Distributions & Analysis

| Feature Metric | Physical Mechanism | Authentic Mean ($\pm \sigma$) | Fake Reenactment Mean ($\pm \sigma$) | Separation | Forensic Significance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Mouth Landmark Jerk ($\sigma_{\Delta^3}$)** | 3rd-order acceleration | $0.021 \pm 0.011$ | $0.019 \pm 0.008$ | $-0.002$ | Blurring in H.264 dampens micro-jerk |
| **Eyes Landmark Jerk ($\sigma_{\Delta^3}$)** | 3rd-order acceleration | $0.014 \pm 0.007$ | $0.013 \pm 0.006$ | $-0.001$ | Neutral flow fields reduce jitter |
| **Boundary Energy Ratio** | Blending seam intensity | $1.08 \pm 0.14$ | $1.06 \pm 0.12$ | $-0.020$ | Codec eliminates 5px boundary ridge |
| **Inner/Outer Sync Score** | Deformation correlation | $0.62 \pm 0.18$ | $0.64 \pm 0.15$ | $+0.020$ | Preserved by affine driving warps |
| **Jaw Curvature Variance** | Rigid skull decoupling | $0.008 \pm 0.004$ | $0.007 \pm 0.003$ | $-0.001$ | Overlapping curvature |

---

## 4. Benchmark & Stop Gate Summary

| Evaluation Protocol | Metric | Phase 18 Result | 95% Confidence Interval | Acceptance Threshold | Stop Gate Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Separation Test (Stop Gate 3.1)** | $\Delta \mu$ | **-0.0266** | N/A | $\ge 0.1000$ ($\ge 0.0500$ min) | **FAILED (STOP)** |
| **Standalone ROC-AUC** | AUC | **0.3325** | [0.1773, 0.5125] | $\ge 0.6000$ | **FAILED** |
| **Null-Hypothesis Control** | Control AUC | **0.5133** | Runs: [0.5250, 0.5400, 0.4750] | $[0.40, 0.60]$ | **PASSED** |
| **Inference Determinism** | Variation | **0.00e+00** | N/A | $< 1.0\times 10^{-6}$ | **PASSED** |
| **Leakage Guardrails** | Anomaly Check | **FLAGGED (Worse than chance)** | N/A | $\ge 0.5000$ on FF++ | **CAUTION (Uninformative Signal)** |

---

## 5. Multi-Phase Per-Family Recall Comparison

The system remains locked on the **honest, audited Phase 16 production baseline**:

| Manipulation Family | Phase 11 Baseline ($\tau = 0.23$) | Phase 16 Audited Baseline | Phase 17 Behavioral Solo | Phase 18 Warping Solo | Phase 18 Active Production State |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Deepfakes (Autoencoder)** | 40.0% | 40.0% | 15.0% | 10.0% | **40.0%** (Unchanged) |
| **FaceSwap (Graphics)** | 35.0% | 35.0% | 10.0% | 10.0% | **35.0%** (Unchanged) |
| **Face2Face (Reenactment)** | 5.0% | 5.0% | 10.0% | 5.0% | **5.0%** (Unchanged) |
| **NeuralTextures (Reenactment)** | 5.0% | 5.0% | 5.0% | 5.0% | **5.0%** (Unchanged) |
| **FaceShifter (Reenactment)** | 10.0% | 10.0% | 10.0% | 5.0% | **10.0%** (Unchanged) |

---

## 6. Synthesis of Findings (Phases 15–18)

Across three rigorous, adversarial investigations:
1. **Phase 16 (Frequency)**: No verified published weights exist; local simulations / random initializations are uninformative and strictly banned.
2. **Phase 17 (Behavioral Dynamics)**: Reenactment fakes transfer kinematics from real human drivers, causing biometric priors to overlap completely with authentic targets.
3. **Phase 18 (Geometric Warping & Boundary Seams)**: H.264 C23 compression blurs high-frequency alpha seams, while dense optical flow warping eliminates discrete landmark jerk.

**Conclusion**: On compressed reenactment videos (C23), unlearned heuristic approaches cannot break the 0.7510 AUC ceiling. Deep spatial-temporal representations (e.g. self-supervised video backbones) with verified public weights are required.
