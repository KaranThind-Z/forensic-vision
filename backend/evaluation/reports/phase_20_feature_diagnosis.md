# Phase 20 Feature Redundancy & Signal Quality Diagnosis

**Date**: 2026-09-26  
**Status**: Priority 0 Diagnostic Complete  
**Scope**: Statistical correlation, variance analysis, and architectural audit of the 4 candidate detector signals.

---

## 1. Pairwise Pearson Correlation Matrix

### 1.1. Validation Split ($N=200$, All 4 Raw Signals Available)

| Feature 1 | Feature 2 | Pearson $r$ | $p$-value | Interpretation |
| :--- | :--- | :--- | :--- | :--- |
| `raw_gend` | `raw_trufor` | **+0.0482** | 0.50 | **Orthogonal** (Semantic CLIP vs. Noise Localization) |
| `raw_gend` | `raw_univfd` | **-0.0590** | 0.41 | **Uncorrelated** (UnivFD signal collapsed on C23) |
| `raw_gend` | `raw_ftcn` | **+0.0166** | 0.82 | **Uncorrelated** (FTCN checkpoint mismatch / random weights) |
| `raw_univfd` | `raw_trufor` | **+0.0893** | 0.21 | **Uncorrelated** |
| `raw_univfd` | `raw_ftcn` | **-0.0404** | 0.57 | **Uncorrelated** |
| `raw_trufor` | `raw_ftcn` | **-0.0072** | 0.92 | **Uncorrelated** |

### 1.2. Training Split ($N=1000$, Active Features)

| Feature 1 | Feature 2 | Pearson $r$ | $p$-value | Interpretation |
| :--- | :--- | :--- | :--- | :--- |
| `cal_gend` | `cal_trufor` | **+0.1241** | $8.34 \times 10^{-5}$ | **Weakly positive correlated**, statistically significant, largely orthogonal modalities. |

---

## 2. Zero-Contribution Feature Autopsy

In Phase 19, the meta-classifier feature contribution was 85.46% `cal_gend` and 14.54% `cal_trufor`, while `cal_univfd` and `cal_ftcn` contributed 0%. The audit reveals the precise technical root cause for each:

### 2.1. `cal_univfd` (UniversalFakeDetect / NPR)
- **Mechanism**: Calculates residual noise after NPR (Neighboring Pixel Relationships) processing and evaluates it via a CLIP linear probe.
- **Root Cause of Collapse**: High sensitivity to H.264 video compression. On FaceForensics++ C23, compression artifacts annihilate high-frequency residuals.
  - On Validation ($N=200$): $raw\_univfd$ mean = 0.0031, std = 0.0304.
  - On Test ($N=200$): $raw\_univfd$ mean = 0.000004, std = 0.000038 ($min=0.2408, max=0.2412$).
- **Conclusion**: The signal collapsed to essentially zero variance on compressed held-out video. Including it adds noise without generalizable discriminative capacity.

### 2.2. `cal_ftcn` (Fully Temporal Convolution Network)
- **Mechanism**: Supposed to extract 3D temporal facial consistency across frames.
- **Root Cause of Collapse**: Severe checkpoint architecture mismatch.
  - The checkpoint file [`models/forensic/ftcn_tt.pth`](file:///e:/Uni,DF/forensic-vision/models/forensic/ftcn_tt.pth) contains 275 keys formatted for a SlowFast/ResNet architecture (`resnet.s1.pathway0_stem.*`).
  - The `FTCNNet` model implementation in `ftcn_adapter.py` expects 56 keys formatted for a pure 3D convolutional network.
  - When loaded with `torch.load(..., strict=False)`, exactly **0 of 56 weights loaded** (0.0% weight matching).
  - Consequently, the model ran on random unitialized weights, outputting a constant uncalibrated value ($std = 0.0$).
- **Protocol Violation Alert**: Per **Hard Rule 2 ("NO random weights. Missing checkpoint = halt")**, running or training on an unweighted network is strictly prohibited.

---

## 3. Data Availability & Feasibility Audit for Priority 1 (DFDC)

The user prompt requests in Priority 1:
- `1.1 Build DFDC-validate calibration manifest. Source: DFDC validation split (~4000 videos).`
- `1.2 Extract features for DFDC samples on all 1000 DFDC samples.`
- `1.3 Merge training sets: FF++ (1000) + DFDC (1000) = 2000 samples.`

### Filesystem Audit Finding: **DFDC DATASET NOT FOUND ON DISK**
A recursive filesystem search across all accessible local storage (`C:\`, `D:\`, `E:\`) confirmed:
1. **0 DFDC video files exist on disk**. The ~4,000 public DFDC validation videos are not present in any directory.
2. In Phase 14, an earlier script (`generate_dfdc_manifest.py`) created mock manifests with synthetic paths (`DFDC_ACTOR_000_vid_00.mp4`), and `run_phase_14_dfdc_calibration.py` used `np.random.seed(140)` to generate simulated detector scores.
3. Under **Hard Rule 1 ("NO synthesized features. Every value must come from real model inference")**, fabricating synthetic scores or simulating 1,000 DFDC samples is explicitly forbidden.

---

## 4. Diagnostic Recommendation & Strategy

1. **Do Not Synthesize DFDC Data**: Because DFDC videos are missing, Priority 1 cannot be executed via real inference. Per STOP GATE rules, execution must halt or pivot to real data that exists on disk.
2. **Available Real Video Data on Disk**:
   - `D:/AutoCAD 2022/archive/FaceForensics++_C23/` contains 1,000 real original videos and thousands of manipulated videos across 5 families.
   - Celeb-DF v2 image crops in `D:/DeepShield2.0/Deep_Shield1.0/datasets/multidataset/` (3,100 train images, 600 val images).
3. **Closing the 0.0103 AUC Gap**:
   - The Late Fusion Probability Ensemble (Priority 3: $\alpha \cdot P_{meta} + (1-\alpha) \cdot P_{heuristic}$) combines the high-recall meta-classifier with the highly-specific Phase 11 heuristic fallback.
   - Rank normalization and feature calibration between `cal_gend` and `cal_trufor`.
