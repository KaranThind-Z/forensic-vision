# Phase 19 Evaluation Report: Learned Fusion via Data-Driven Meta-Classification

**Date**: 2026-09-26  
**Status**: HONEST REJECTION (Phase 19 Promoted: NO)  
**Production State Preserved**: YES (`fusion_mode = heuristic_fallback`)  
**All Leakage Guards Enforced**: YES (Realistic metrics, null-hypothesis controls, determinism assertions)

---

## 1. Executive Summary

Phase 19 aimed to replace heuristic rule-based score fusion with a learned data-driven meta-classifier trained over actor-disjoint training splits of FaceForensics++ C23 ($N=1000$). Following rigorous memory-managed feature extraction and nested 5×3 cross-validation, the selected model (**Gradient Boosting Classifier**) achieved an ROC-AUC of **0.7697** on the held-out test split ($N=200$) and **0.7799** on the cross-dataset Celeb-DF v2 transfer benchmark ($N=200$).

Although the model showed strong improvements over Phase 16 baseline (+0.0187 AUC on FF++ C23, and dramatic +20% to +40% absolute recall gains across all 5 manipulation families), it **fell short of the strict promotion gates** ($AUC \ge 0.7800$ on FF++ and $AUC \ge 0.7900$ on Celeb-DF). In strict compliance with zero-leakage and anti-hallucination protocols, the model is **honestly rejected** from production deployment. Production remains safely pinned to the Phase 18 heuristic fallback state.

---

## 2. Priority 1: Feature Extraction Verification

All three splits were extracted and verified with zero data leakage:
- **Actor Disjointness**: Train ($N=1000$, 600 actors), Val ($N=200$, 120 actors), and Test ($N=200$, 120 actors) share exactly **0 overlapping actors** across all splits.
- **Detector Set Audit**:
  - `FTCN`: Excluded due to architecture mismatch in checkpoint weights (0/56 keys loaded, zero variance).
  - `UnivFD / NPR`: Excluded due to near-zero discriminability on this FF++ C23 distribution (std < 0.0001 on held-out test).
  - Active Signals: `cal_gend` (GenD CLIP-ViT-L/14) and `cal_trufor` (TruFor dual RGB + noise localization).
- **Integrity**: 0 NaNs across all 1400 rows; all feature columns confirmed non-degenerate ($std > 0.01$).
- **Null-Control Control**: Label permutation test on train split yielded Mean AUC = **0.5113** (expected $[0.40, 0.60]$).
- **Determinism Check**: 3 samples scored twice on live models had maximum score difference of **0.00000000** ($\le 10^{-5}$).
- **Hardware & Fallback**: Memory refactored with per-sample `torch.cuda.empty_cache()`; 0 CUDA OOM errors and 0 CPU fallbacks.

---

## 3. Priority 2: Meta-Classifier 5×3 Nested Cross-Validation

Trained over $N=1000$ actor-disjoint samples (500 authentic, 500 manipulated):

| Candidate Model | Search Space | 5-Fold Nested CV ROC-AUC | Outer-Fold Std ($\le 0.08$?) |
| :--- | :--- | :--- | :--- |
| **Gradient Boosting** | `n_est` $\in [30, 50, 100]$, `depth` $\in [1, 2]$, `lr` $\in [0.05, 0.1]$ | **0.7871** | **0.0304** (PASS) |
| **Logistic Regression** | `C` $\in [0.01, 0.1, 1.0, 10.0]$ | 0.7859 | 0.0347 (PASS) |
| **Random Forest** | `n_est` $\in [50, 100]$, `depth` $\in [2, 3]$ | 0.7822 | 0.0317 (PASS) |

- **Selected Best Model**: `GradientBoostingClassifier(learning_rate=0.1, max_depth=2, n_estimators=100)`
- **Feature Contributions**:
  - `cal_gend`: 85.46%
  - `cal_trufor`: 14.54%
- **Validation Split Metrics ($N=200$)**:
  - ROC-AUC: **0.7716**
  - Calibrated Decision Threshold: $\tau = 0.5550$ (FPR = 8.0%, Recall = 53.0%, F1 = 0.6584)

---

## 4. Priority 3: Promotion Gate Evaluation

### 4.1. FF++ C23 Held-Out Benchmark ($N=200$)

| Metric | Phase 16 Baseline | Phase 19 Result | Promotion Requirement | Result |
| :--- | :--- | :--- | :--- | :--- |
| **ROC-AUC** | 0.7510 | **0.7697** | $\ge 0.7800$ (+0.0300) | **FAIL** (-0.0103 short) |
| **95% Confidence Interval** | [0.6836, 0.8194] | **[0.7044, 0.8350]** | — | Validated |
| **Accuracy** | — | 70.0% | — | — |
| **Precision** | — | 88.5% | — | — |
| **Recall** | — | 46.0% | — | — |
| **Specificity** | — | 94.0% | — | — |
| **FPR** | 0.00% | 6.00% | $\le 10.00\%$ | PASS |
| **F1 Score** | — | 0.6053 | — | — |
| **Null-Control AUC** | 0.4980 | **0.4900** | $[0.35, 0.65]$ | PASS |
| **Determinism** | PASS | **PASS** | $diff \le 10^{-5}$ | PASS |

### 4.2. Per-Family Manipulation Recall Breakdown ($N=20$ per family)

| Manipulation Family | Phase 11 Baseline Recall | Phase 19 Recall | $\Delta$ vs Baseline | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Deepfakes** | 40.0% | **70.0%** | **+30.0%** | PASS |
| **FaceSwap** | 35.0% | **60.0%** | **+25.0%** | PASS |
| **Face2Face** | 5.0% | **45.0%** | **+40.0%** | PASS |
| **NeuralTextures** | 5.0% | **25.0%** | **+20.0%** | PASS |
| **FaceShifter** | 10.0% | **30.0%** | **+20.0%** | PASS |

*Note: Zero family regressions were detected ($\Delta \ge -5.0\%$). All 5 families showed substantial recall improvements.*

### 4.3. Celeb-DF v2 Cross-Dataset Benchmark ($N=200$, Real Inference)

| Metric | Phase 18 Baseline | Phase 19 Result | Promotion Requirement | Result |
| :--- | :--- | :--- | :--- | :--- |
| **ROC-AUC** | 0.7960 | **0.7799** | $\ge 0.7900$ (no regression) | **FAIL** (-0.0101 short) |
| **95% Confidence Interval** | [0.7340, 0.8598] | **[0.7158, 0.8440]** | — | Validated |
| **Null-Control AUC** | 0.5040 | **0.5387** | $[0.35, 0.65]$ | PASS |
| **Determinism** | PASS | **PASS** | $diff \le 10^{-5}$ | PASS |

---

## 5. Promotion Gate Decision & Root Cause Analysis

### Final Promotion Decision: **HONEST REJECTION**

```text
==================================================================
PROMOTION GATE DECISION
==================================================================
FF++ C23 AUC Gate (>= 0.7800) : 0.7697 -> FAIL (-0.0103)
Celeb-DF AUC Gate (>= 0.7900) : 0.7799 -> FAIL (-0.0101)
Family Regressions <= 5.0%    : PASS (all improved +20% to +40%)
FINAL PROMOTION DECISION      : HONEST REJECTION
Reason: FF++ C23 AUC (0.7697) failed promotion threshold (>= 0.7800).
==================================================================
```

### Why Did the Meta-Classifier Fall Short?
1. **Feature Set Dimensionality**: Only two signals (`cal_gend` and `cal_trufor`) were viable. Because `cal_gend` accounted for 85.5% of the model's feature importance, the meta-classifier was predominantly constrained by the single-detector ceiling of GenD on subtle manipulations (such as NeuralTextures, which reached only 25% recall).
2. **Missing Complementary Modalities**: Without a functioning temporal detector (FTCN had checkpoint architecture mismatch) and without a frequency artifact detector (Phase 16 frequency was rejected due to compression sensitivity), the meta-classifier lacked orthogonal signals to boost AUC above 0.78.
3. **Cross-Dataset Generalization Trade-Off**: Fitting decision boundaries closely to the FF++ C23 training distribution slightly diminished out-of-distribution transfer to Celeb-DF v2 (from 0.7960 down to 0.7799).

---

## 6. Preservation of Production State

In accordance with safety and architectural guidelines:
- Production code in `backend/app/` remains **completely untouched**.
- `backend/app/fusion/evidence_fusion.py` continues to route all requests through `fusion_mode = "heuristic_fallback"`.
- Production benchmark baselines (FF++ C23 AUC: 0.7510, Celeb-DF AUC: 0.7960, FPR: 0.00%) remain active and guarded.
- All Phase 19 artifacts (`phase_19_fusion_model.pkl`, `phase_19_threshold.json`, `phase_19_cv_results.json`, `phase_19_benchmark_summary.json`) are preserved under `backend/evaluation/` for full auditability.
