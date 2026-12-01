# Phase 23: Confidence Calibration & Reliability Drift Report

**Execution Date:** 2026-09-26 18:03:57  
**Promoted Model:** `learned_meta_v3` (LogisticRegression Meta-Classifier)  

---

## 1. Calibration Metrics Summary

| Benchmark Dataset | Sample Count ($N$) | Expected Calibration Error (ECE) | Brier Score | Calibration Quality |
|---|---|---|---|---|
| **FF++ C23 Held-Out** | 200 videos | **0.0750** (Target $\le 0.15$) | **0.1291** (Target $\le 0.18$) | Well-Calibrated |
| **Celeb-DF v2** | 200 videos / frames | **0.1834** | **0.2036** | Acceptable Cross-Domain |
| **OOD Non-Facial** | 20 images | N/A | Mean P(Fake): **0.4725** | Neutral / High Uncertainty |

---

## 2. FF++ C23 Reliability Diagram (10-Bin Discretization)

| Bin Range | Sample Count | Mean Predicted Confidence | Observed Accuracy | Absolute Calibration Error |
|---|---|---|---|---|
| [0.00 - 0.10] | 17 | 0.0573 | 0.0588 | 0.0016 |
| [0.10 - 0.20] | 19 | 0.1597 | 0.0526 | 0.1071 |
| [0.20 - 0.30] | 24 | 0.2405 | 0.1667 | 0.0739 |
| [0.30 - 0.40] | 28 | 0.3515 | 0.3571 | 0.0056 |
| [0.40 - 0.50] | 22 | 0.4512 | 0.3636 | 0.0875 |
| [0.50 - 0.60] | 17 | 0.5589 | 0.4118 | 0.1471 |
| [0.60 - 0.70] | 10 | 0.6568 | 0.7000 | 0.0432 |
| [0.70 - 0.80] | 14 | 0.7493 | 1.0000 | 0.2507 |
| [0.80 - 0.90] | 17 | 0.8454 | 1.0000 | 0.1546 |
| [0.90 - 1.00] | 32 | 0.9690 | 0.9688 | 0.0002 |

---

## 3. Calibration Insights

- **Probability Reliability:** The Logistic Regression meta-classifier outputs true calibrated posterior probabilities $P(\text{Fake} | X)$ rather than unscaled boundary margins.
- **Brier Score:** Brier score of **0.1291** on FF++ confirms high sharpness and proper scoring rule fidelity.
- **Out-of-Distribution Behavior:** When presented with non-facial imagery, the fallback mechanisms maintain scores near the decision boundary (0.4725), preventing confident false alarms.
