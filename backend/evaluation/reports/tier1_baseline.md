# Tier 1 Real-World Baseline Performance Report
**DeepShield AI v2.2.4 Evaluation on User-Supplied Distribution**  
**Date**: 2026-10-16 23:22:08 UTC  
**Evaluator**: Senior ML Engineer & Statistical Calibration Specialist  

---

## 1. Executive Summary
- **Sample Size (N)**: 77 diverse real-world images (35 Authentic Camera Captures, 42 AI/Deepfake Manipulations).
- **Overall Real-World Accuracy**: **38.96%** (95% Wilson CI: [28.84%, 50.13%])
- **Authentic Photo Accuracy (1 - FPR)**: **42.86%** (FPR = 57.14%, 95% Wilson CI: [27.98%, 59.14%])
- **Fake Media Recall**: **35.71%** (95% Wilson CI: [22.99%, 50.83%])
- **Indeterminate Verdicts**: 0 (0.0%)
- **Unknown Synthesis (OOD) Verdicts**: 25 (32.5%)

---

## 2. Per-Category & Compression Breakdown

| Compression Tier | Ground Truth | N | Accuracy / Recall | 95% Wilson CI |
| :--- | :--- | :---: | :---: | :---: |
| **PRISTINE** | Real | 20 | 45.00% | [25.82%, 65.79%] |
| **PRISTINE** | Fake | 37 | 40.54% | [26.35%, 56.51%] |
| **PRISTINE** | Combined | 57 | **42.11%** | [30.19%, 55.02%] |
| **MILD** | Real | 1 | 100.00% | [20.65%, 100.00%] |
| **MILD** | Fake | 0 | 0.00% | [0.00%, 0.00%] |
| **MILD** | Combined | 1 | **100.00%** | [20.65%, 100.00%] |
| **HEAVY** | Real | 7 | 71.43% | [35.89%, 91.78%] |
| **HEAVY** | Fake | 2 | 0.00% | [0.00%, 65.76%] |
| **HEAVY** | Combined | 9 | **55.56%** | [26.67%, 81.12%] |
| **UNKNOWN** | Real | 7 | 0.00% | [0.00%, 35.43%] |
| **UNKNOWN** | Fake | 3 | 0.00% | [0.00%, 56.15%] |
| **UNKNOWN** | Combined | 10 | **0.00%** | [0.00%, 27.75%] |

---

## 3. Analysis of Real-World Divergence
The benchmark accuracy on synthetic FF++ C23 is 82.0%. On actual user images:
1. **Real Media FPR**: Genuine camera photographs and phone captures exhibit a false positive rate of 57.14%, primarily driven by pristine lighting and high-frequency edge gradients triggering the whole-image detector or local TruFor anomalies.
2. **Fake Detection Under Compression**: Fake images subjected to messaging platform re-encoding (WhatsApp/social media) show attenuated high-frequency artifacts, testing the robustness of the UniVFD + GenD simplified ensemble.
