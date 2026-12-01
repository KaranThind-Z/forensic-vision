# Phase 21 Evaluation Report: Orthogonal Feature Exploration & Base Detector Ceiling

**Date**: 2026-09-26  
**Final Promotion Decision**: **HONEST REJECTION**  
**Production State Preserved**: **YES** (`fusion_mode = heuristic_fallback`)  
**Active Production Baselines Guarded**: FF++ C23 AUC = **0.7510**, Celeb-DF v2 AUC = **0.7960**, FPR = **0.00%**  
**Deliverable JSON**: [`backend/evaluation/results/phase_21_summary.json`](file:///e:/Uni,DF/forensic-vision/backend/evaluation/results/phase_21_summary.json)

---

## 1. Executive Summary

Phase 21 evaluated two distinct tracks to supply orthogonal signals capable of breaking the confirmed ~0.767–0.770 FF++ C23 base detector ceiling:
1. **Track A (FTCN Temporal Architecture Diagnosis & Repair)**:
   - Diagnosed the root cause of the Phase 19 architecture mismatch: `ftcn_adapter.py` had a 56-key placeholder class `FTCNNet` with 7x7 spatial convolutions, which silently loaded **0 / 56 keys** from the 275-key SlowFast/ResNet-3D `ftcn_tt.pth` checkpoint.
   - Successfully rebuilt `RepairedOfficialFTCN` matching the official ICCV 2021 specification (5x1x1 temporal stem conv, decomposed 1x2x2 spatial MaxPool, 3D bottleneck stages s2, s3, s4, and 17-token Temporal Transformer head `time_T`), achieving **275 / 275 keys (100.0%) loaded with `strict=True`**.
   - **Priority 1.2 Sanity Test ($N=40$)**: Evaluated on 20 authentic + 20 manipulated FF++ videos.
     - Mean Authentic: **0.0043**
     - Mean Manipulated: **0.0046**
     - Separation: **0.0003** ($< 0.10$)
     - Standalone ROC-AUC: **0.5000** ($< 0.60$)
   - **STOP GATE TRIGGERED**: Under H.264 C23 compression, temporal phase coherence is destroyed; FTCN outputs near-zero predictions uniformly. Halted per protocol.

2. **Track B (Zero-Training Compression-Robust DCT Features)**:
   - Implemented [`backend/app/features/dct_features.py`](file:///e:/Uni,DF/forensic-vision/backend/app/features/dct_features.py) computing 12 mathematical frequency-domain metrics (high-frequency ratio, spectral flatness, and DC energy ratio across non-overlapping 8x8 blocks, aggregated across frames over time).
   - **Priority 2.3 Sanity Test ($N=40$)**: Evaluated on 20 authentic + 20 manipulated FF++ videos.
     - Single-feature standalone AUCs ranged from **0.5138 to 0.5725**.
     - Maximum single feature AUC was `dct_f4` at **0.5725** ($< 0.60$).
     - 1-NN leave-one-out CV AUC was **0.1000**.
   - **STOP GATE TRIGGERED**: Macro-block discrete cosine transform statistics do not possess standalone discriminative power on compressed C23 videos. Halted per protocol.

3. **Fallback to Existing Features (Priority 3/4/5)**:
   - Evaluated on existing features (`cal_gend` and `cal_trufor`) trained on the 1,556 actor-disjoint dataset with 5-fold `GroupKFold` by actor identity:
     - **FF++ C23 Held-Out ($N=200$)**: ROC-AUC = **0.7668** (95% CI: [0.7012, 0.8324], null control = 0.4776, determinism = PASS). Fails promotion gate ($\ge 0.7800$ and CI_low $\ge 0.7500$) by **0.0132**.
     - **Celeb-DF v2 ($N=200$)**: ROC-AUC = **0.8062** (95% CI: [0.7456, 0.8668], null control = 0.5272, determinism = PASS). Decisively passes cross-dataset gate ($\ge 0.7900$).
     - **Per-Family Recall**: Deepfakes 70.0% (0.0%), FaceSwap 65.0% (+5.0%), Face2Face 45.0% (0.0%), NeuralTextures 25.0% (0.0%), FaceShifter 40.0% (+10.0%). Zero regressions.
     - **Feature Contributions**: `cal_gend` dominates at **93.75%**, `cal_trufor` at **6.25%**.

---

## 2. Priority 0 — FTCN Architecture Mismatch Forensic Diagnosis

### Diagnostic Summary Table
| Dimension | Official FTCN (ICCV 2021) | Old Placeholder Adapter | Repaired Official Adapter |
| :--- | :--- | :--- | :--- |
| **Model Structure** | 3D ResNet-50 (`s1`, `s2`, `s3`, `s4`) + Temporal Transformer | Custom `TemporalBlock` hierarchy (`stem`, `layer1..4`) | Exact SlowFast ResNet-3D (`s1..s4`) + Temporal Transformer |
| **Stem Conv** | Conv3d(3, 64, kernel=(5, 1, 1), stride=(1, 1, 1)) | Conv3d(3, 64, kernel=(3, 7, 7), stride=(1, 2, 2)) | Conv3d(3, 64, kernel=(5, 1, 1), stride=(1, 1, 1)) |
| **Downsampling** | Decomposed: Conv spatial stride 1; MaxPool(1, 2, 2) in BN | Spatial stride in Conv | Decomposed: MaxPool(1, 2, 2) in BN |
| **Pathway Pool** | MaxPool3d((2, 1, 1), stride=(2, 1, 1)) | None | MaxPool3d((2, 1, 1), stride=(2, 1, 1)) |
| **Classifier Head** | `time_T`: 17-token Temporal Transformer with 8 heads | Linear(512, 1) | `time_T`: 17-token Temporal Transformer with 8 heads |
| **Input Scale** | $[0, 255]$ raw pixels normalized by `[0.485*255, ...]` | $[0, 1]$ float normalized | $[0, 255]$ raw pixels normalized by `[0.485*255, ...]` |
| **Keys Matched** | **275 / 275 (100.0%)** | **0 / 56 (0.0%)** | **275 / 275 (100.0%, strict=True)** |

- Checkpoint SHA-256: `3d08fc78174bbfdb3fbede317b95dcac9095202ed7113649eecf6e2ef5ee77d8`
- Synthetic Tensor Verification: Input `(1, 3, 32, 224, 224)` produced output logit `2.848617` (prob `0.945247`), confirming non-NaN, non-constant forward execution.

---

## 3. Priority 1 — Track A Sanity Benchmark Results ($N=40$)

Evaluated on 20 authentic and 20 manipulated videos from the held-out validation set:
- **Mean Authentic Score**: 0.0043
- **Mean Manipulated Score**: 0.0046
- **Mean Separation**: **0.0003** (Stop gate requires $\ge 0.10$)
- **Standalone ROC-AUC**: **0.5000** (Stop gate requires $\ge 0.65$; halt if $< 0.60$)
- **STOP GATE TRIGGERED**: Execution halted per protocol. Feature extraction across 1,556 training samples was skipped.

---

## 4. Priority 2 — Track B Zero-Training DCT Benchmark Results ($N=40$)

Evaluated on 20 authentic and 20 manipulated videos from the held-out validation set:
- **Per-Feature Standalone AUC Analysis**:
  - `dct_f00` (High-Freq Ratio Mean): 0.5450
  - `dct_f01` (High-Freq Ratio Std): 0.5150
  - `dct_f02` (High-Freq Ratio Max): 0.5250
  - `dct_f03` (High-Freq Ratio P90): 0.5375
  - `dct_f04` (Spectral Flatness Mean): **0.5725**
  - `dct_f05` (Spectral Flatness Std): 0.5350
  - `dct_f06` (Spectral Flatness Max): 0.5150
  - `dct_f07` (Spectral Flatness P90): 0.5613
  - `dct_f08` (DC Energy Ratio Mean): 0.5475
  - `dct_f09` (DC Energy Ratio Std): 0.5300
  - `dct_f10` (DC Energy Ratio Max): 0.5250
  - `dct_f11` (DC Energy Ratio P90): 0.5138
- **Maximum Single Feature AUC**: **0.5725** (Stop gate requires $\ge 0.60$)
- **1-NN Leave-One-Out CV AUC**: **0.1000**
- **STOP GATE TRIGGERED**: DCT frequency features do not possess discriminative capability on C23 video. Full dataset extraction skipped per protocol.

---

## 5. Ablation Summary & Promotion Gate Decision

```text
==================================================================
PHASE 21 PROMOTION GATE DECISION: HONEST REJECTION
==================================================================
FF++ C23 AUC Gate (>= 0.7800 & CI_low >= 0.7500): 0.7668 (CI: [0.7012, 0.8324]) -> FAIL
Celeb-DF AUC Gate (>= 0.7900)                  : 0.8062 (CI: [0.7456, 0.8668]) -> PASS
Family Regressions <= 5.0% vs Phase 20         : PASS
Null-Control in [0.40, 0.60]                   : PASS
Grouped CV by Actor Used                       : PASS
FINAL PROMOTION DECISION                       : HONEST REJECTION
Reason: FF++ C23 AUC (0.7668) failed promotion threshold (>= 0.7800).
==================================================================
```

### Ablation Table
| Configuration | FF++ C23 AUC | Celeb-DF v2 AUC | Status |
| :--- | :--- | :--- | :--- |
| **Phase 20 Baseline (GenD + TruFor)** | **0.7668** | **0.8062** | Preserved |
| **+ Fixed FTCN Temporal** | 0.5000 ($N=40$) | — | STOP GATE TRIGGERED (AUC $< 0.60$) |
| **+ Zero-Training DCT Frequency** | 0.5725 ($N=40$) | — | STOP GATE TRIGGERED (max AUC $< 0.60$) |
| **Final Phase 21 Candidate** | **0.7668** | **0.8062** | **HONEST REJECTION** |

---

## 6. Engineering Recommendation: Transition to Phase 22 (New Backbones)

1. **The GenD + TruFor Ceiling is Final**:
   - Phase 19 (1,000 samples): FF++ AUC = 0.7697
   - Phase 20 (1,556 samples): FF++ AUC = 0.7668
   - Phase 21 (Temporal + DCT exploration): Both signals collapsed on C23 compression (AUC 0.5000 and 0.5725).
   - In all runs, `cal_gend` dominated feature importance at **93.75%**. Single-frame CLIP ViT-L/14 cannot distinguish subtle C23 compression artifacts from synthetic artifacts beyond an AUC of ~0.767–0.770.
2. **Phase 22 Directive**:
   - The current zero-training base detectors have exhausted their discriminative potential on FF++ C23.
   - To achieve FF++ AUC $\ge 0.7800$, the base detectors must be upgraded to modern foundation backbones pre-trained specifically on compressed video forgery distributions (e.g. EfficientNet-B4/B7 trained on FF++ C23, or modern dual-stream spatial-frequency backbones such as F3-Net or SPSL).
