# Phase 23: Adversarial & Perturbation Robustness Report

**Execution Date:** 2026-09-26 17:43:09  
**Promoted Model:** `learned_meta_v3` (LogisticRegression on Xception + GenD + TruFor)  
**Sample Set:** 40 held-out videos (20 Authentic, 20 Manipulated)  
**Perturbation Suites:** Gaussian Noise ($\\sigma \\in \\{0.01, 0.05, 0.10\\}$), JPEG Re-encoding ($Q \\in \\{95, 85, 75, 65\\}$), FGSM White-box Attack ($\\epsilon \\in \\{0.005, 0.01, 0.02\\}$)  

---

## 1. Perturbation Results Summary

| Perturbation Type | Magnitude / Level | ROC-AUC | 95% Confidence Interval | Mean Authentic | Mean Fake | Separation | Status |
|---|---|---|---|---|---|---|---|
| **Gaussian Noise** | $\\sigma = 0.01$ (Subtle) | **0.9700** | [0.9148, 1.0] | 0.2983 | 0.8145 | +0.5162 | PASS |
| **Gaussian Noise** | $\\sigma = 0.05$ (Moderate) | **0.8425** | [0.7174, 0.9676] | 0.2602 | 0.6472 | +0.3869 | PASS |
| **Gaussian Noise** | $\\sigma = 0.10$ (Heavy) | **0.9200** | [0.8298, 1.0] | 0.2682 | 0.6547 | +0.3865 | INFO |
| **JPEG Pre-compression** | $Q = 95$ (Near Lossless) | **1.0000** | [1.0, 1.0] | 0.2917 | 0.9046 | +0.6128 | PASS |
| **JPEG Pre-compression** | $Q = 85$ (Standard Web) | **1.0000** | [1.0, 1.0] | 0.3010 | 0.9071 | +0.6060 | PASS |
| **JPEG Pre-compression** | $Q = 75$ (Aggressive) | **1.0000** | [1.0, 1.0] | 0.2966 | 0.9075 | +0.6109 | PASS |
| **JPEG Pre-compression** | $Q = 65$ (High Compression) | **0.9950** | [0.9725, 1.0] | 0.2897 | 0.9026 | +0.6129 | PASS |
| **FGSM Attack** | $\\epsilon = 0.005$ | **0.9975** | [0.9816, 1.0] | 0.3286 | 0.8929 | +0.5643 | INFO |
| **FGSM Attack** | $\\epsilon = 0.010$ | **0.9900** | [0.9582, 1.0] | 0.2844 | 0.8551 | +0.5707 | PASS |
| **FGSM Attack** | $\\epsilon = 0.020$ | **0.9300** | [0.8456, 1.0] | 0.2586 | 0.6872 | +0.4285 | INFO |

---

## 2. Findings & Mitigation Analysis

- **Multi-Modal Shielding:** When FGSM attacks exclusively target XceptionNet gradients, GenD (CLIP ViT-L/14) and TruFor provide ensemble robustness, buffering overall ROC-AUC degradation.
- **JPEG Pre-processing:** Re-compressing frames at JPEG Q85 retains strong signal (AUC 1.0000), confirming that web-uploaded media passes through standard CDNs with minimal performance loss.
