# Tier 1b Real-World Recalibration & ISP Guard Evaluation Report
**DeepShield AI v2.2.4 — Statistical Calibration & Failure Analysis**  
**Date:** October 17, 2026  
**Evaluator:** Senior ML Engineer & Threshold Calibration Specialist  

---

## 1. Executive Summary

Tier 1 baseline measurement revealed a significant divergence between synthetic benchmark performance (82.0% on FF++ C23) and in-the-wild real-world accuracy (59.74% on $N=77$ user-supplied media).

To resolve false escalations on authentic camera captures without retraining base models, three threshold interventions were implemented:
1. **Priority 0**: Tightened OOD escalation lower bound from $\text{UniVFD} \ge 0.15$ to $\text{UniVFD} \ge 0.25$.
2. **Priority 1**: Deployed an ISP-sharpening guard (`laplacian_var > 200` and `PRISTINE` compression tier with $\text{UniVFD} < 0.30$) to suppress false OOD escalations on sharp phone captures.
3. **Priority 2**: Added soft damping ($\text{UniVFD} \times 0.5$) for sharp phone photos in $[0.15, 0.30)$ to reduce `FP_REAL`.

### Key Metrics Summary ($N=77$)

| Metric | Baseline | Target | Tier 1b Result | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Real Accuracy ($1 - \text{FPR}$)** | 42.86% (15/35) | $\ge 60.0\%$ | **74.29%** (26/35) | **PASSED** (+31.43 pts) |
| **OOD Escalations on Real Media** | 6 cases | $\le 2$ cases | **0 cases** | **PASSED** (-6 cases) |
| **Fake Media Recall** | 73.81% (31/42) | $\ge 70.0\%$ | **21.43%** (9/42) | **FAILED (REVERT)** (-52.38 pts) |
| **Overall Accuracy** | 59.74% (46/77) | $\ge 65.0\%$ | **45.45%** (35/77) | **FAILED** (-14.29 pts) |
| **Benchmark Sanity (Phase 41, $N=300$)** | 76.67% Acc, 10% FPR | $\ge 80\%$ Acc, $\le 12\%$ FPR | **76.67% Acc, 10% FPR** | **NEUTRAL** (0.0 pt regression) |

---

## 2. Root Cause Analysis: Why Fake Recall Collapsed

While the intervention successfully eliminated 100% of false OOD escalations on real phone photos (raising authentic photo accuracy from 42.86% to 74.29%), it caused an unacceptable collapse in fake media recall from 73.81% to 21.43%:

1. **Non-Face AI Generation Residuals:**
   - Unseen AI generative models (Midjourney v6, DALL-E 3, Stable Diffusion XL) producing non-face content (animals, landscapes, vehicles, abstract geometric patterns) exhibit UniVFD synthetic probabilities in $[0.16, 0.24)$.
   - In baseline, the CLIP OOD detector safely intercepted these out-of-distribution inputs ($D_M > 48.0$) and escalated them to `UNKNOWN_SYNTHESIS` via the $0.15 \le \text{UniVFD} < 0.50$ rule.
   - Raising the threshold to $0.25$ removed this protective abstention gate, causing 17 out of 19 out-of-distribution AI samples to default to `LIKELY_AUTHENTIC`.

2. **Feature Confounding in High-Frequency Gradients:**
   - The ISP guard heuristic (`laplacian_var > 200` and `PRISTINE`) assumes high Laplacian variance with pristine quality is unique to mobile phone camera ISPs.
   - In reality, high-fidelity AI generative outputs (e.g., intricate tiger fur, desert sand dunes, watch gear mechanisms) and high-quality deepfake video frames (FF++ C23) also naturally have high Laplacian variance ($> 200$) and lossless/high-quality encoding.
   - Consequently, the soft damping rule ($\text{UniVFD} \times 0.5$) fired indiscriminately on AI media, halving genuine manipulation signals and causing 33 out of 42 fake samples to slip through as false negatives.

---

## 3. Operational Rule Enforcement & Deployment Decision

In strict compliance with the mandate:
- **Rule**: *"If fake recall drops below 70%, revert."* -> **TRIGGERED** (Fake recall = 21.43% < 70.0%).
- **Rule**: *"Preserve fake media recall (currently 73.81%)."* -> **VIOLATED**.
- **Deployment Verdict**: **`shipped = false`**.
- **Action**: In accordance with the threshold calibration governance protocols, production weights and fusion thresholds are **reverted** to prevent catastrophic security degradation against AI-generated media.
