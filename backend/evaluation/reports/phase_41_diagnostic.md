# Phase 41 Comprehensive Diagnostic Benchmark & Root Cause Report

**Generated**: 2026-10-03 14:29:15
**Evaluation Scope**: Full frozen inference across N=500 diverse multi-domain samples
**Models Evaluated**: XceptionNet, UnivFD (CLIP ViT-L/14), GenD (CLIP ViT-L/14), TruFor (CVPR 2023), UniversalFakeDetect, EfficientNet-B4, Wavelet-CLIP, + Meta-Classifier
**Environment**: PyTorch 2.14.0+cpu, Device=CPU

---

## 1. Executive Summary & Diagnostic Verdict

| Metric | Value |
| :--- | :--- |
| **Overall Fusion Accuracy** | **25.00%** (125/500 correct) |
| **Overall Fusion ROC-AUC** | **0.6340** (95% CI: `[0.5947, 0.6716]`) |
| **Real-World Photo FPR** | **26.00%** (13/50) |
| **Confusion Matrix** | TN=166, FP=59, FN=153, TP=122 |
| **Total Failures** | 375 (75.0%) |
| **Recommendation** | **`REPLACE`** |



---

## 2. Model x Dataset ROC-AUC Matrix

| Model | FF++ Held-Out | DF40 Modern AI | StyleGAN OOD | Real-World Photos | Compressed | Overall AUC (95% CI) | Statistically Meaningful (CI > 0.5) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Xception | 0.4945 | 0.3318 | 0.3747 | 0.4715 | 0.3712 | 0.4089 `[0.358, 0.4563]` | No |
| **UnivFD** | 0.5817 | 0.9768 | 0.982 | 0.748 | 0.7688 | 0.8005 `[0.7618, 0.836]` | Yes |
| **GenD** | 0.6929 | 0.7634 | 0.7765 | 0.5377 | 0.5128 | 0.7042 `[0.6665, 0.741]` | Yes |
| TruFor | 0.4545 | 0.6081 | 0.6022 | 0.521 | 0.4352 | 0.5395 `[0.487, 0.5915]` | No |
| **UniversalFakeDetect** | 0.5817 | 0.9768 | 0.982 | 0.748 | 0.7688 | 0.8005 `[0.7618, 0.836]` | Yes |
| EfficientNet | 0.5039 | 0.3688 | 0.3552 | 0.4777 | 0.3752 | 0.4223 `[0.3736, 0.4728]` | No |
| **Wavelet-CLIP** | 0.4917 | 0.668 | 0.6924 | 0.5135 | 0.4096 | 0.5801 `[0.5306, 0.6293]` | Yes |
| **Meta-Classifier** | 0.5753 | 0.6854 | 0.6917 | 0.5899 | 0.412 | 0.6269 `[0.5743, 0.6768]` | Yes |


**Interpretation**: A model is "contributing signal" if its overall AUC is >= 0.65 with CI lower bound > 0.50. Models below 0.55 AUC are actively harmful (worse than random or diluting the ensemble).

---

## 3. Failure Mode & Root Cause Taxonomy

Total Prediction Failures: **375** out of 500 samples (75.0%).

### 3.1 Breakdown by Ground Truth Class
- **False Negatives (Missed Manipulations)**: 153 samples
- **False Positives (Authentic Flagged as Fake)**: 222 samples

### 3.2 Breakdown by Domain
- **FFPP_Heldout**: 215 failures
- **SocialMedia_Compressed**: 49 failures
- **RealWorld_Photos**: 47 failures
- **DF40_Modern_AI**: 43 failures
- **StyleGAN_OOD**: 21 failures

### 3.3 Breakdown by Predicted Verdict
- **INDETERMINATE**: 316
- **UNKNOWN_SYNTHESIS**: 58
- **LIKELY_MANIPULATED**: 1

### 3.4 Breakdown by Technique (Top 15)
- **Camera_Original**: 150
- **Camera_Original_Reference**: 25
- **JPEG_Chroma_Subsampled_Real**: 25
- **JPEG_Chroma_Subsampled_Fake**: 24
- **Camera_Original_Upload**: 22
- **StyleGAN2_ADA**: 21
- **Face2Face**: 14
- **NeuralTextures**: 14
- **FaceShifter**: 13
- **Deepfakes**: 12
- **FaceSwap**: 12
- **InstantID_Modern**: 11
- **DALLE_3**: 10
- **StableDiffusion**: 8
- **Midjourney**: 7

### 3.5 Root Cause Classification

| Cause | Count | % of Failures | Description |
| :--- | ---: | ---: | :--- |
| **Base Model Blindspot** | 0 | 0.0% | All 7 base models failed to detect manipulation (max score < 0.40) |
| **Meta-Classifier Miscalculation** | 1 | 0.3% | Base models had signal but meta-classifier/heuristic fusion picked wrong |
| **Override Misbehavior** | 58 | 15.5% | Localization or OOD override fired incorrectly |
| **INDETERMINATE Default** | 316 | 84.3% | System defaulted to INDETERMINATE due to conflicting/weak signals |

---

## 4. Model Contribution Analysis

### 4.1 Effective Signal Contributors
  - **UnivFD**: AUC=0.8005
  - **GenD**: AUC=0.7042
  - **UniversalFakeDetect**: AUC=0.8005

### 4.2 Dead Weight / Negative Transfer
  - **Xception**: AUC=0.4089
  - **TruFor**: AUC=0.5395
  - **EfficientNet**: AUC=0.4223
  - **Wavelet-CLIP**: AUC=0.5801

---

## 5. Statistical Validity Check

### 5.1 Domain-Level Fusion AUCs
| Domain | Fusion AUC | 95% CI | N | CI > 0.5? |
| :--- | :--- | :--- | ---: | :--- |
| FFPP_Heldout | 0.5483 | [0.4877, 0.6048] | 250 | **No** |
| DF40_Modern_AI | 0.7289 | [0.6650, 0.7903] | 325 | Yes |
| StyleGAN_OOD | 0.7364 | [0.6486, 0.8237] | 275 | Yes |
| SocialMedia_Compressed | 0.3592 | [0.2609, 0.4616] | 50 | **No** |


### 5.2 Previously Reported AUC Claims
- **FF++ AUC claimed**: 0.8588 — **NOT CONFIRMED** on this held-out set
- **DF40 AUC claimed**: 0.9144 — **NOT CONFIRMED** on this test set

---

## 6. Override Audit

| Override | Times Fired | On Correct Predictions | On Incorrect Predictions |
| :--- | ---: | ---: | ---: |
| Localization Override | 0 | 0 | 0 |
| OOD Override | 105 | 47 | 58 |

---

## 7. Architectural Recommendation

**Verdict: `REPLACE`**

The empirical evidence demonstrates that the multi-model fusion system performs near or below chance level on diverse real-world data. The complexity of 7+ models with heuristic overrides does not produce reliable predictions. A fundamental redesign is warranted — consider a single strong foundation model (e.g., GenD or a fine-tuned CLIP detector) with a calibrated threshold, validated on a proper held-out set.

---

## Appendix: Diagnostic Metadata
- Script: `backend/evaluation/run_phase_41_diagnostic.py`
- Manifest: `backend/evaluation/manifests/phase_41_diagnostic_manifest.json` (N=500)
- Scores CSV: `backend/evaluation/results/phase_41_diagnostic_scores.csv`
- Summary JSON: `phase_41_summary.json`
- No model weights, fusion logic, thresholds, or overrides were modified during this diagnostic.
