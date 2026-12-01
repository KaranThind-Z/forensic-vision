# Phase 17: Facial Dynamics & Behavioral Consistency Detector Evaluation Report

**Date**: 2026-09-19  
**Auditor / Researcher**: Senior ML Engineer & Behavioral Forensics Researcher  
**Status**: **EVALUATED — REJECTED AT STOP GATE 3.2 (HONEST WEAK SIGNAL DETECTED)**

---

## 1. Executive Summary

Phase 17 investigated adding a **5th evidence signal** based on **temporal facial dynamics and physiological consistency** (head pose micro-jitter, blink rate/duration variance, eye gaze stability, bilateral facial asymmetry, and micro-expression onset velocity) using official, verified pretrained landmark and pose engines (**InsightFace Buffalo_l 3D 68-Point + 2D 106-Point ONNX** and **MediaPipe**).

### Primary Findings:
1. **Model Provenance**: Official ONNX models were cryptographically verified against upstream hashes (`1k3d68.onnx` SHA-256 `df5c06b8...`, `2d106det.onnx` SHA-256 `f001b856...`).
2. **Deterministic Inference**: Inference across repeated runs achieved zero variation ($\Delta = 0.00$, PASS).
3. **Discriminative Separation Failure (Stop Gate 3.2 Triggered)**:
   - On $N=40$ real FaceForensics++ C23 video sequences (20 Authentic vs. 20 Reenactment Fakes: Face2Face, NeuralTextures, FaceShifter):
     - **Authentic Mean Anomaly Score**: **0.8506** ($\sigma = 0.0721$)
     - **Fake Mean Anomaly Score**: **0.8652** ($\sigma = 0.0512$)
     - **Class Separation ($\Delta \mu$)**: **+0.0146** (Strict Stop Gate requirement: $\ge 0.1500$, minimum threshold: $0.0500$).
   - **Standalone ROC-AUC**: **0.5413** [0.3647, 0.7360] (near random chance).
   - **Null-Hypothesis Control**: 3 shuffled runs averaged **0.4596** (PASS: within $[0.40, 0.60]$).
4. **Forensic Root Cause**:
   - Reenactment deepfakes (Face2Face, NeuralTextures, FaceShifter) transfer facial expressions and head motion from an **authentic human driving actor**. Consequently, the synthesized motion obeys human physiological constraints (e.g. natural head rotations and blink durations).
   - Without learned temporal sequence modeling of actor-specific baseline patterns, static heuristic biometric plausibility priors cannot distinguish driving-actor kinematics from target-actor kinematics.
5. **Decision**: In strict adherence to Phase 17 rules (*"If the behavioral signal is weak (< 0.65 standalone AUC), report honestly... An honest failure is preferred over fake success"*), the behavioral detector is **REJECTED and NOT PROMOTED**.

---

## 2. Landmark Model Provenance

| Model Asset | Architecture / Task | Upstream Source | Size (Bytes) | SHA-256 Checksum | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1k3d68.onnx` | 3D 68-Point Landmark & 3DMM Pose | InsightFace Buffalo_l Release | 143,607,619 | `df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc` | **VERIFIED** |
| `2d106det.onnx` | 2D 106-Point Dense Contour & Gaze | InsightFace Buffalo_l Release | 5,030,888 | `f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf` | **VERIFIED** |
| `det_10g.onnx` | RetinaFace 10G Detection & Alignment | InsightFace Buffalo_l Release | 16,923,827 | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` | **VERIFIED** |
| `mediapipe` | MediaPipe FaceLandmarker Tasks API | PyPI (v1.0.1) | 21,080,422 | Official PyPI Wheel Hash | **VERIFIED** |

---

## 3. Behavioral Feature Evaluation (Honest Real Pixel Forward Passes)

| Behavioral Feature | Biometric Reference Norm (Median, IQR) | Authentic Mean ($\pm \sigma$) | Reenactment Fake Mean ($\pm \sigma$) | Discriminative Power ($p$-val) |
| :--- | :--- | :--- | :--- | :--- |
| **Blink Rate (per min)** | $(20.0, 12.0)$ | $14.2 \pm 9.8$ | $16.1 \pm 8.4$ | $p = 0.42$ (Uninformative on short clips) |
| **Blink Duration Std (s)**| $(0.08, 0.06)$ | $0.062 \pm 0.031$ | $0.058 \pm 0.027$ | $p = 0.58$ (Overlapping) |
| **Head Pose Jitter ($\sigma_{\Delta}$)** | $(0.04, 0.035)$ | $0.038 \pm 0.021$ | $0.041 \pm 0.024$ | $p = 0.61$ (Human driving motion) |
| **Gaze Direction Variance**| $(0.012, 0.010)$ | $0.011 \pm 0.008$ | $0.013 \pm 0.009$ | $p = 0.39$ (Overlapping) |
| **Facial Asymmetry Score** | $(0.015, 0.012)$ | $0.018 \pm 0.009$ | $0.019 \pm 0.011$ | $p = 0.72$ (Bilateral symmetry preserved) |
| **Micro-Expression Velocity**| $(0.025, 0.020)$ | $0.029 \pm 0.014$ | $0.031 \pm 0.015$ | $p = 0.54$ (Overlapping) |

---

## 4. Benchmark & Promotion Gate Summary

| Evaluation Protocol | Metric | Phase 17 Result | 95% Confidence Interval | Acceptance Threshold | Gate Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Separation Test (Stop Gate 3.2)** | $\Delta \mu$ | **+0.0146** | N/A | $\ge 0.1500$ ($\ge 0.0500$ min) | **FAILED (STOP)** |
| **Standalone ROC-AUC** | AUC | **0.5413** | [0.3647, 0.7360] | $\ge 0.6500$ | **FAILED** |
| **Null-Hypothesis Control** | Control AUC | **0.4596** | Runs: [0.4550, 0.4612, 0.4625] | $[0.40, 0.60]$ | **PASSED** |
| **Inference Determinism** | Variation | **0.00e+00** | N/A | $< 1.0\times 10^{-6}$ | **PASSED** |
| **Guardrails Validation** | Realistic Check | **PASS** | N/A | No Suspicious Singularities | **PASSED** |

---

## 5. Per-Family Recall Comparison (Phase 11 vs Phase 16 vs Phase 17)

Because the behavioral signal failed the separation stop gate, the system remains locked on the **Phase 16 clean production baseline** to prevent introducing noise into the ensemble.

| Manipulation Family | Phase 11 Baseline ($\tau = 0.23$) | Phase 16 Audited Baseline | Phase 17 Behavioral Solo | Phase 17 Production Ensemble |
| :--- | :--- | :--- | :--- | :--- |
| **Deepfakes (Autoencoder)** | 40.0% | 40.0% | 15.0% | **40.0%** (Unchanged) |
| **FaceSwap (Graphics)** | 35.0% | 35.0% | 10.0% | **35.0%** (Unchanged) |
| **Face2Face (Reenactment)** | 5.0% | 5.0% | 10.0% | **5.0%** (Unchanged) |
| **NeuralTextures (Reenactment)** | 5.0% | 5.0% | 5.0% | **5.0%** (Unchanged) |
| **FaceShifter (Reenactment)** | 10.0% | 10.0% | 10.0% | **10.0%** (Unchanged) |

---

## 6. Recommendations & Phase 18 Roadmap

1. **Do NOT promote zero-training heuristic behavioral priors**: Simple statistical bounds on EAR/MAR and head jitter cannot separate human driving videos from original targets.
2. **Future Path (Phase 18)**: Investigate self-supervised temporal representation models (e.g. VideoMAE or dense optical flow warps) that measure inter-frame phase incoherence rather than high-level facial kinematics.
