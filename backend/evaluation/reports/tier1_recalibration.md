# Tier 1 Fusion Threshold Recalibration Report
**Statistical Calibration & Threshold Search on User Distribution**

---

## 1. Calibration Setup
- **Baseline Threshold**: `FUSION_SIMPLE_THRESHOLD = 0.1776` (fitted on FF++ C23 actor-disjoint split)
- **Calibration Split**: 60% stratified (46 samples)
- **Held-Out Test Split**: 40% stratified (31 samples)
- **Search Space**: Grid search $\tau \in [0.05, 0.50]$ in steps of $0.01$
- **Optimization Criterion**: Maximize $F_1$ subject to $FPR \le 0.10$ and $Real\ Accuracy \ge 0.85$ (fallback $FPR \le 0.15$).

---

## 2. Calibration Search Results
- **Selected Threshold**: $\tau^* = 0.0500$
- **Calibration Set $F_1$ Score**: 0.4167 (Real Acc: 38.10%, Fake Recall: 40.00%)

---

## 3. Held-Out Evaluation Comparison

| Metric | Current Threshold (0.1776) | Candidate Threshold (0.0500) | Delta |
| :--- | :---: | :---: | :---: |
| **Real Accuracy (1 - FPR)** | 42.86% | 42.86% | **+0.00 pts** |
| **Real FPR** | 57.14% | 57.14% | **-0.00 pts** |
| **Fake Recall** | 52.94% | 52.94% | **+0.00 pts** |
| **Overall Accuracy** | 48.39% | 48.39% | **+0.00 pts** |
| **$F_1$ Score** | 52.94% | 52.94% | **+0.00 pts** |

---

## 4. Deployment Decision
- **Required Improvement**: $\Delta F_1 \ge +3.0$ points.
- **Observed Improvement**: $\Delta F_1 = +0.00$ points.
- **Shipped**: **`False`**
- **Action**: Recalibration did not yield a statistically significant improvement of >= 3 points on the held-out test distribution. The existing threshold (0.1776) is preserved to prevent over-fitting.
