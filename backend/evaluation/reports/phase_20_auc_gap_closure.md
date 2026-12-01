# Phase 20 Evaluation Report: FaceForensics++ Unused Actor Partition Expansion

**Date**: 2026-09-26  
**Status**: HONEST REJECTION (Phase 20 Promoted: NO)  
**Production State Preserved**: YES (`fusion_mode = heuristic_fallback`)  
**Strict Guardrails Enforced**: Realistic metric bounds, randomized label null controls, determinism checks, GroupKFold by actor identity.

---

## 1. Executive Summary & Strategy Selection

In Phase 19, the data-driven meta-classifier achieved:
- **FaceForensics++ C23**: ROC-AUC **0.7697** (falling 0.0103 short of the $\ge 0.7800$ promotion gate).
- **Celeb-DF v2**: ROC-AUC **0.7799** (falling 0.0101 short of the $\ge 0.7900$ cross-dataset gate).
- Reenactment family recall improved substantially (+20% to +40% across all 5 families).

Three options were evaluated to bridge this remaining 0.01 AUC gap:
- **Option 1 / Option C (Celeb-DF calibration expansion)**: **REJECTED**. Audit confirmed that 55/55 Celeb-DF test identities overlap with candidate training identities, causing catastrophic test set contamination.
- **Option A (Late-fusion ensemble $\alpha \cdot P_{meta} + (1-\alpha) \cdot P_{heuristic}$)**: **REJECTED**. Re-audited under strict validation-only parameter selection. Val-optimal $\alpha = 0.01$ produced test AUC of **0.7725**, which remains below the 0.7800 gate.
- **Option B (FaceForensics++ Unused Actor Partition)**: **SELECTED & EXECUTED**. Enlisted genuinely fresh, untouched actors from the FF++ C23 dataset on disk with 100% actor-disjointness guarantees.

---

## 2. Priority 0: Re-Audit of Option A Alpha Protocol

A strict zero-leakage protocol was executed to audit late-fusion ensembling:
1. Search $\alpha \in [0.0, 1.0]$ **exclusively on the validation split** (`phase_19_features_val.csv`, $N=200$).
2. Identify $\alpha^*$ that maximizes validation ROC-AUC without accessing test labels.
3. Apply that exact $\alpha^*$ blindly to the held-out test split (`phase_19_features_test.csv`, $N=200$).

### Audit Findings:
- **Validation Split**: Best $\alpha = 0.01$ yielding Validation ROC-AUC = **0.7795**.
- **Held-Out Test Split**: At $\alpha = 0.01$, Test ROC-AUC = **0.7725** (95% CI: [0.7075, 0.8375]).
- **Null-Hypothesis Control**: Mean AUC = **0.4882** (runs: [0.4662, 0.5081, 0.4903], in $[0.40, 0.60]$).
- **Determinism Check**: $diff = 0.00000000$ (PASS).

**Conclusion**: Because $0.7725 < 0.7800$, late-fusion ensembling is decisively **REJECTED** as a Phase 20 promotion mechanism.

---

## 3. Priority 0.5: Phase 19 Authentic Source Audit Finding

A forensic audit of the 500 authentic training samples in `backend/evaluation/manifests/phase_19_train.json` was conducted:
- **Total Authentic Entries**: 500
- **Distinct Sample IDs**: 500
- **Distinct File Paths**: 500
- **Distinct Actor IDs**: 500
- **Actors Appearing Multiple Times in Authentic Set**: **0**

### Evaluation Hygiene Finding (Actor Grouping in CV):
- Each authentic sample in Phase 19 train corresponds to a distinct actor and unique video file.
- However, the 100 manipulated actors in Phase 19 train were derived from the same pool of 500 actors.
- Phase 19 cross-validation utilized standard `StratifiedKFold`, meaning different videos belonging to the same actor could be partitioned across training and validation folds during internal CV.
- **Mandatory Guardrail for Phase 20**: Phase 20 adopted **`GroupKFold(n_splits=5, groups=train_actor_ids)`**, ensuring zero actor identity leakage between CV folds.

---

## 4. Priority 1: FaceForensics++ Unused Actor Manifest Construction

From the 1,000 original videos in FF++ C23 on disk:
- **Phase 19 Used Actors**: 703 (Train: 500, Val: 100, Test: 103)
- **Unused Original Actors Available**: **297 actors** ($\ge 100$, PASS)
- **Actors with All 5 Manipulation Families Available**: **278 actors**

### Manifest Sizing & Sampling (Option 2 — 556 Samples):
- **Authentic Videos**: 278 samples (1 original video per actor: `original/{actor}.mp4`)
- **Manipulated Videos**: 278 samples (1 video per actor, balanced cycling across 5 families):
  - Deepfakes: 56
  - Face2Face: 56
  - FaceShifter: 56
  - FaceSwap: 55
  - NeuralTextures: 55
- **Class Balance**: Exactly **1:1** (278 authentic : 278 manipulated).
- **Artifact**: Saved to [`backend/evaluation/manifests/phase_20_ffpp_unused_manifest.json`](file:///e:/Uni,DF/forensic-vision/backend/evaluation/manifests/phase_20_ffpp_unused_manifest.json).

### Disjointness Verification:
- $\text{set}(unused\_actor\_ids) \cap \text{set}(phase\_19\_train\_actor\_ids) = \emptyset$ (Overlap: **0**)
- $\text{set}(unused\_actor\_ids) \cap \text{set}(phase\_19\_val\_actor\_ids) = \emptyset$ (Overlap: **0**)
- $\text{set}(unused\_actor\_ids) \cap \text{set}(phase\_19\_test\_actor\_ids) = \emptyset$ (Overlap: **0**)
- Verification tests in [`backend/tests/test_phase_20_manifest_disjoint.py`](file:///e:/Uni,DF/forensic-vision/backend/tests/test_phase_20_manifest_disjoint.py) passed **2/2 GREEN**.

---

## 5. Priority 2: Feature Extraction Pipeline & Integrity

Features were extracted using the memory-safe sequential inference pipeline:
- **Samples Processed**: 556 / 556
- **CUDA OOM Fallbacks**: 0 CPU fallbacks triggered
- **Feature Sanity Checks**:
  - `cal_gend`: mean = 0.5496, std = 0.2381 (std > 0.01: PASS)
  - `cal_trufor`: mean = 0.6090, std = 0.0301 (std > 0.01: PASS)
- **Integrity**: Exactly 0 NaNs across all rows.
- **Output Artifact**: [`backend/evaluation/results/phase_20_features_ffpp_unused.csv`](file:///e:/Uni,DF/forensic-vision/backend/evaluation/results/phase_20_features_ffpp_unused.csv).

---

## 6. Priority 3: Combined Retraining & Model Selection

### 6.1. Dataset Merging:
- Phase 19 Train: 1,000 samples (500 auth, 500 fake)
- Phase 20 Unused: 556 samples (278 auth, 278 fake)
- **Combined Training Set**: **1,556 samples** (778 auth, 778 fake — exactly **50.00% : 50.00%** balance)
- **Unique Train Actors**: 878
- **Unique Test Actors**: 120
- **Train/Test Actor Overlap**: **0** (strictly disjoint)

### 6.2. 5-Fold Grouped Cross-Validation (by actor_id):
| Candidate Model | Search Grid | Grouped CV ROC-AUC | Outer-Fold Std ($\le 0.08$?) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Gradient Boosting** | `n_est` $\in [30, 50, 100]$, `depth` $\in [1, 2]$, `lr=0.05` | **0.7787** | **0.0256** | **WINNER (PASS)** |
| **Random Forest** | `n_est` $\in [50, 100]$, `depth` $\in [2, 3]$ | 0.7724 | 0.0190 | PASS |
| **Logistic Regression** | $C \in [0.01, 0.1, 1.0, 10.0]$ | 0.7650 | 0.0305 | PASS |

- **Winning Model Configuration**: `GradientBoostingClassifier(learning_rate=0.05, max_depth=2, n_estimators=100)`
- **Feature Contributions**:
  - `cal_gend`: **93.75%**
  - `cal_trufor`: **6.25%**
- **Validation Split Metrics ($N=200$)**:
  - Validation ROC-AUC: **0.7918** (improved from 0.7716 in Phase 19)
  - Calibrated Decision Threshold: $\tau = 0.4480$ (Val F1: 0.6909, FPR $\le 10\%$)

---

## 7. Priority 4: Held-Out & Cross-Dataset Benchmark Evaluation

### 7.1. FaceForensics++ C23 Held-Out Benchmark ($N=200$)
| Metric | Phase 16 Baseline | Phase 19 Result | Phase 20 Result | Promotion Requirement | Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ROC-AUC** | 0.7510 | 0.7697 | **0.7668** | $\ge 0.7800$ | **FAIL (-0.0132)** |
| **95% Confidence Interval** | [0.6836, 0.8194] | [0.7044, 0.8350] | **[0.7012, 0.8324]** | CI_low $> 0.7500$ | **FAIL (0.7012)** |
| **Accuracy** | — | 70.0% | **72.0%** | — | — |
| **Precision** | — | 88.5% | **90.7%** | — | — |
| **Recall (Sensitivity)** | — | 46.0% | **49.0%** | — | — |
| **Specificity** | — | 94.0% | **95.0%** | — | — |
| **False Positive Rate** | 0.00% | 6.00% | **5.00%** | $\le 10.00\%$ | PASS |
| **F1 Score** | — | 0.6053 | **0.6364** | — | — |
| **Null-Control Mean AUC** | 0.4980 | 0.4900 | **0.4776** | $[0.40, 0.60]$ | PASS |
| **Determinism Check** | PASS | PASS | **PASS** ($0.00000000$) | $diff \le 10^{-5}$ | PASS |

### 7.2. Per-Family Manipulation Recall Breakdown ($N=20$ per family)
| Manipulation Family | Phase 11 Baseline Recall | Phase 19 Recall | Phase 20 Recall | $\Delta$ vs Phase 19 | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Deepfakes** | 40.0% | 70.0% | **70.0%** | $+0.0\%$ | PASS |
| **FaceSwap** | 35.0% | 60.0% | **65.0%** | **+5.0%** | PASS |
| **Face2Face** | 5.0% | 45.0% | **45.0%** | $+0.0\%$ | PASS |
| **NeuralTextures** | 5.0% | 25.0% | **25.0%** | $+0.0\%$ | PASS |
| **FaceShifter** | 10.0% | 30.0% | **40.0%** | **+10.0%** | PASS |

*Note: Zero family regressions were detected ($\Delta \ge -5.0\%$). FaceSwap and FaceShifter recalls improved further.*

### 7.3. Celeb-DF v2 Cross-Dataset Transfer Benchmark ($N=200$)
| Metric | Phase 18 Baseline | Phase 19 Result | Phase 20 Result | Promotion Requirement | Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ROC-AUC** | 0.7960 | 0.7799 | **0.8062** | $\ge 0.7900$ | **PASS (+0.0162)** |
| **95% Confidence Interval** | [0.7340, 0.8598] | [0.7158, 0.8440] | **[0.7456, 0.8668]** | — | Validated |
| **Accuracy** | — | — | **75.5%** | — | — |
| **Null-Control Mean AUC** | 0.5040 | 0.5387 | **0.5272** | $[0.40, 0.60]$ | PASS |
| **Determinism Check** | PASS | PASS | **PASS** | $diff \le 10^{-5}$ | PASS |

---

## 8. Priority 5: Promotion Gate Decision & Root Cause Analysis

### Final Promotion Decision: **HONEST REJECTION**

```text
==================================================================
PROMOTION GATE DECISION
==================================================================
FF++ C23 AUC Gate (>= 0.7800 & CI_low >= 0.7500): 0.7668 (CI: [0.7012, 0.8324]) -> FAIL
Celeb-DF AUC Gate (>= 0.7900)                  : 0.8062 (CI: [0.7456, 0.8668]) -> PASS
Family Regressions <= 5.0% vs P19              : PASS
Null-Control in [0.40, 0.60]                   : PASS
FINAL PROMOTION DECISION                       : HONEST REJECTION
Reason: FF++ C23 AUC (0.7668) failed promotion threshold (>= 0.7800).
==================================================================
```

### Critical Architectural Finding & Diagnosis:
1. **Celeb-DF Generalization Succeeded Decisively**: By expanding the actor pool from 500 to 878 actors ($N=1556$), out-of-distribution transfer to Celeb-DF v2 jumped from **0.7799** to **0.8062**, easily surpassing the 0.7900 gate. The expanded actor pool substantially reduced overfitting to specific facial identities.
2. **The Base Detector Ceiling**: Despite expanding FF++ training data by 55.6% (from 1000 to 1556 samples), FF++ C23 AUC remained essentially flat (0.7697 $\to$ 0.7668, $\Delta = -0.0029$).
3. **Confirmed Lack of Feature Diversity**: As monitored in Priority 3.4, `cal_gend` accounted for **93.75%** of the model's feature importance, with `cal_trufor` at only **6.25%**. 
   - GenD (CLIP ViT-L/14) alone has an empirical ceiling of ~0.76–0.77 on compressed FF++ C23 videos because it inspects single-frame semantic artifacts.
   - Without orthogonal features (e.g. video temporal dynamics or compression-robust frequency representations), feeding more training data from the exact same two detectors simply fits the same GenD ceiling more tightly.
4. **Phase 21 Actionable Directive**: **Phase 21 needs better, truly diverse features, NOT more data.** Specifically, integrating an operative temporal detector (repairing the FTCN architecture mismatch) or a noise-residual detector will provide the orthogonal signals necessary to push FF++ C23 AUC past 0.7800.

---

## 9. Preservation of Production State

In accordance with safety and architectural guidelines:
- Production code in `backend/app/` remains **completely untouched**.
- `backend/app/fusion/evidence_fusion.py` continues to route all requests through `fusion_mode = "heuristic_fallback"`.
- Production benchmark baselines (FF++ C23 AUC: 0.7510, Celeb-DF AUC: 0.7960, FPR: 0.00%) remain active and guarded.
- All Phase 20 artifacts (`phase_20_ffpp_unused_manifest.json`, `phase_20_features_ffpp_unused.csv`, `phase_20_features_train_combined.csv`, `phase_20_fusion_model.pkl`, `phase_20_threshold.json`, `phase_20_cv_results.json`, `phase_20_benchmark_summary.json`) are persisted under `backend/evaluation/` for full auditability.
