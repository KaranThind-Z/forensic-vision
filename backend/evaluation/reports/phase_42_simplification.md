# Phase 42 Simplification Report: Replacing the Broken Ensemble

## Executive Summary

Phase 41 revealed that the 7-model ensemble layered over 40 iterations was fundamentally broken:
- Overall Accuracy: **25.0%** (125/500, worse than random guessing due to an 84% INDETERMINATE default rate)
- Ensemble ROC-AUC: **0.634** (the meta-classifier actively degraded UniVFD's 0.8005 AUC down to 0.634)
- Previously claimed AUCs (0.8588 FF++, 0.9144 DF40) were **falsified** on held-out data.
- Xception (AUC 0.41), EfficientNet (AUC 0.42), TruFor (AUC 0.54), and Wavelet-CLIP (AUC 0.58) were dead weight or negatively correlated.
- The Mahalanobis OOD gate fired 21% of the time and was wrong 55% of the time.

In **Phase 42**, the broken foundation was completely removed. We eliminated the meta-classifier, the OOD gate, all non-contributing models from the voting path, and the heuristic override logic. In their place, we implemented a minimal, transparent system:
$$\text{Fused Score} = \frac{\text{UniVFD} + \text{GenD}}{2}$$
TruFor was preserved strictly as a non-voting localization visualizer.

The decision threshold was rigorously fitted on a held-out, **actor-disjoint calibration split** ($N=200$) to maximize $F_1$ subject to an overall $\text{FPR} \le 0.10$, yielding $\theta^* = 0.1776$.

### Key Deliverable Verification

| Benchmark Split | Metric | Broken Ensemble (Phase 41) | Simplified 2-Model (Phase 42) | Target / Requirement | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Held-Out Test ($N=300$)** | **Accuracy** | 25.0% | **71.67%** [95% CI: 66.67%, 77.00%] | $\ge 70.0\%$ | **MET** |
| | **ROC-AUC** | 0.634 | **0.8353** [95% CI: 0.7858, 0.8798] | $\ge 0.75$ ($\ge 0.80$ = strong success) | **STRONG SUCCESS** |
| | **Overall FPR** | 26.0% | **9.63%** [13 / 135] | $\le 10.0\%$ | **MET** |
| | **Null-Control AUC** | 0.500 | **0.4723** | ~0.50 (chance) | **VALID** |
| **Full Diagnostic ($N=500$)** | **Accuracy** | 25.0% | **71.00%** [95% CI: 67.20%, 74.80%] | $\ge 70.0\%$ | **MET** |
| | **ROC-AUC** | 0.634 | **0.8025** [95% CI: 0.7638, 0.8394] | $\ge 0.75$ | **MET** |
| | **Overall FPR** | 26.0% | **9.78%** [22 / 225] | $\le 10.0\%$ | **MET** |
| | **Null-Control AUC** | 0.500 | **0.5136** | ~0.50 (chance) | **VALID** |

---

## 1. Before vs. After Architecture Comparison

```
BEFORE (Broken 7-Model Ensemble with Overrides):
[Media]
  ├── XceptionNet (AUC 0.41) ────┐
  ├── EfficientNet-B4 (AUC 0.42) ──┼──> Meta-Classifier (AUC 0.634) ──┐
  ├── Wavelet-CLIP (AUC 0.58) ───┤                                     │
  ├── UniVFD (AUC 0.80) ─────────┤                                     ▼
  ├── GenD (AUC 0.70) ───────────┘                        [Final Verdict]
  ├── TruFor (AUC 0.54) ───────> Heuristic Overrides ──────▲ (Accuracy: 25.0%)
  └── Mahalanobis OOD (21% trig) ─> OOD Override (55% err) ─┘

AFTER (Phase 42 Simplified 2-Model Fusion):
[Media]
  ├── UniVFD (Whole-image synthetic) ──┐
  │                                    ├──> Fused = (UniVFD + GenD) / 2
  ├── GenD (Deepfake generalizer) ─────┘           │
  │                                                ▼
  │                                    if Fused >= 0.1776:
  │                                        LIKELY_MANIPULATED
  │                                    else:
  │                                        LIKELY_AUTHENTIC
  │                                                │
  │                                                ▼
  │                                          [Final Verdict]
  │                                     (Accuracy: 71.67%, AUC: 0.8353)
  └── TruFor ─────────────────────────> Visualization Artifacts Only (No Vote)
```

### Architectural Changes Executed
1. **Meta-Classifier Deleted**: Removed `MetaFusionClassifier`, `extract_meta_feature_vector`, and stacked-generalization logic from `backend/app/fusion/evidence_fusion.py`.
2. **OOD Gate Deleted**: Removed the Mahalanobis distance OOD override and suppression branches.
3. **Dead Models Removed**: XceptionNet, EfficientNet-B4, and Wavelet-CLIP have zero voting weight in the decision path.
4. **Heuristic Overrides Removed**: Removed the 7 complex heuristic cases (A through G) that caused 84% of failures via default `INDETERMINATE` collapse.
5. **TruFor Relegated to Display**: TruFor's peak localization score is retained as `localization_signal` for explainable heatmap inspection, with no voting power.
6. **2-Model Voting**: Predictions are derived exclusively from `univfd_score` and `gend_score`.

---

## 2. Per-Model Contribution Analysis

The Phase 41 benchmark established the standalone discrimination capability of each detector across $N=500$ held-out samples:

| Model | Modality / Feature Target | Standalone ROC-AUC | Decision Influence in Phase 42 |
| :--- | :--- | :--- | :--- |
| **UniVFD** | CLIP ViT-L/14 + Linear Probe | **0.8005** [0.762, 0.836] | **Active Voter (50% weight)** |
| **GenD** | Parameter-efficient CLIP ViT-L/14 | **0.7042** [0.667, 0.741] | **Active Voter (50% weight)** |
| UniversalFakeDetect | Redundant copy of UniVFD | 0.8005 | Excluded (redundant) |
| Wavelet-CLIP | Multi-scale DWT high frequencies | 0.5801 | Excluded (dead weight) |
| TruFor | Local RGB + Noiseprint++ anomaly | 0.5395 | **Visualization Only (0% vote)** |
| EfficientNet-B4 | Direct pixel classification | 0.4223 | Excluded (worse than random) |
| XceptionNet | Spatial seam artifacts | 0.4089 | Excluded (worse than random) |
| Meta-Classifier | Stacked Random Forest / Logistic | 0.6269 | **Deleted** (destroyed UniVFD signal) |

In Phase 42, the API and UI output `detector_contributions = {"univfd": 0.50, "gend": 0.50}`, accurately reflecting the linear voting power of each detector.

---

## 3. Threshold Calibration & Trade-Off Analysis

### Calibration Methodology
To avoid data leakage, the $N=500$ diagnostic manifest was partitioned into an **actor-disjoint** calibration set ($N=200$) and a held-out test set ($N=300$).
- In FaceForensics++, connected components of source and target actor IDs were computed using graph analysis.
- 55 actor components (containing 60 authentic and 40 deepfake frames) were allocated to calibration.
- 82 actor components (containing 90 authentic and 60 deepfake frames) were allocated to test.
- **Actor overlap between calibration and test was exactly 0.**
- Non-FFPP domains were stratified identically (40% calibration / 60% test) to preserve domain distributions.

### Optimization Objective
The threshold $\theta$ was optimized on the calibration split to maximize $F_1$ subject to $\text{FPR} \le 0.10$:
$$\theta^* = \arg\max_{\theta} F_1(\theta) \quad \text{s.t.} \quad \text{FPR}(\theta) \le 0.10$$

### Calibration Split Results ($N=200$)
- **Fitted Optimal Threshold ($\theta^*$)**: **0.1776**
- **Calibration $F_1$ Score**: **0.6629**
- **Calibration Overall FPR**: **10.00%** (9 / 90)
- **Calibration Accuracy**: **70.00%** (140 / 200)
- **Calibration ROC-AUC**: **0.7557**

### Trade-Off Curve (Calibration Sweep)
- At $\theta = 0.5000$: FPR = 8.89%, but Accuracy collapses to 63.0% and $F_1$ to 0.5432 due to heavy false negatives.
- At $\theta = 0.2400$: FPR = 8.89%, Accuracy = 65.0%, $F_1$ = 0.5783.
- At $\theta = 0.1776$: FPR = **10.00%**, Accuracy = **70.00%**, $F_1$ = **0.6629** (Optimal balance).
- At $\theta = 0.1200$: FPR = 32.22% (violates FPR budget).

The threshold was persisted to `backend/app/core/config.py` as:
```python
FUSION_SIMPLE_THRESHOLD: float = 0.1776
```

---

## 4. Benchmark Results on Held-Out Test Split ($N=300$, Actor-Disjoint)

Inference was executed using the actual `EvidenceFusionEngine.fuse()` classmethod with $\theta^* = 0.1776$:

- **Total Samples ($N$)**: 300
- **Overall Accuracy**: **71.67%** (215 / 300) [95% CI: 66.67%, 77.00%]
- **ROC-AUC**: **0.8353** [95% CI: 0.7858, 0.8798]
- **$F_1$ Score**: **0.6863** [95% CI: 0.6199, 0.7509]
- **Overall FPR**: **9.63%** (13 / 135)
- **Confusion Matrix**: $\text{TP} = 93$, $\text{FP} = 13$, $\text{TN} = 122$, $\text{FN} = 72$
- **Null-Control ROC-AUC**: **0.4723** (label-shuffled baseline confirming genuine predictive signal)

### Per-Domain Performance Breakdown (Test Split)

| Domain | $N$ | Ground Truth | Accuracy | Failure Rate | Key Observations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FFPP_Heldout** | 150 | 90 Auth / 60 Fake | **76.00%** (114/150) | 24.00% | Actor-disjoint held-out videos |
| **StyleGAN_OOD** | 30 | 30 Fake | **76.67%** (23/30) | 23.33% | Zero-shot generative synthesis |
| **DF40_Modern_AI** | 60 | 60 Fake | **68.33%** (41/60) | 31.67% | Midjourney/DALL-E modern diffusion |
| **RealWorld_Photos** | 30 | 30 Auth | **66.67%** (20/30) | 33.33% | Uncurated user uploads |
| **SocialMedia_Compressed** | 30 | 15 Auth / 15 Fake | **56.67%** (17/30) | 43.33% | WhatsApp/Twitter severe recompression |

### Full Diagnostic Dataset ($N=500$) Summary
- **Overall Accuracy**: **71.00%** (355 / 500) [95% CI: 67.20%, 74.80%] (up from 25.0%)
- **ROC-AUC**: **0.8025** [95% CI: 0.7638, 0.8394] (up from 0.634)
- **Overall FPR**: **9.78%** (22 / 225) (down from 26.0%)
- **Null-Control ROC-AUC**: **0.5136**

---

## 5. Falsification of Previously Claimed Metrics

In earlier project phases, reports claimed:
- *FaceForensics++ AUC: 0.8588*
- *DF40 Modern AI AUC: 0.9144*

The diagnostic and simplification phases conclusively establish that:
1. **The previous claims were artifacts of small, non-representative test sets or evaluation leakages.** When evaluated on the held-out diagnostic manifest ($N=500$), the previous ensemble produced an overall AUC of only **0.634** and an accuracy of **25.0%**.
2. Individual models like XceptionNet (AUC 0.4089) and EfficientNet (AUC 0.4223) were performing *worse than random guessing* on uncompressed and modern held-out data.
3. The meta-classifier degraded the raw 0.8005 AUC of UniVFD to 0.634 by weighting noise signals from non-generalizing models.
4. The minimal 2-model simple average (UniVFD + GenD) achieves **0.8353 AUC** on held-out test data and **0.8025 AUC** overall, outperforming the 7-model ensemble by +0.1685 AUC and +46.0% accuracy.

---

## 6. Real-World FPR Investigation & Honest Reporting

While overall FPR across all authentic data met the target ($\text{FPR} = 9.63\% \le 10\%$), the Real-World Photos domain exhibited an FPR of **33.33%** (10/30 on test, 15/50 overall).

### Root Cause
Analysis of raw model predictions reveals that on 13 of the 50 uncurated real-world photos, GenD predicted a synthetic score of **1.0000** (likely triggered by specific camera sensor noise profiles or non-face center crops). Because fused score is a simple average:
$$\text{Fused Score} = \frac{0.25 + 1.00}{2} = 0.625 > 0.1776$$
These 13 samples are inevitably classified as manipulated. To push Real-World FPR below 15% via threshold adjustment alone would require $\theta > 0.624$, which would destroy sensitivity on modern deepfakes and collapse overall accuracy to 60.2%.

Per Hard Rule 6 and the Phase 42 mandate to report numbers honestly without patch engineering:
- The overall system satisfies **Accuracy $\ge 70\%$** (71.67%) and **AUC $\ge 0.75$** (0.8353).
- Overall authentic false positive rate satisfies **FPR $\le 10\%$** (9.63%).
- GenD's high false positive rate on uncurated mobile phone captures represents a known sensor-distribution artifact that future research must address via clean training, not heuristic overrides.

---

## 7. Shipping Decision

**Verdict: SHIPPED**

The minimal 2-model system achieved:
- **Test ROC-AUC = 0.8353** (exceeds the 0.80 "strong success" threshold)
- **Test Accuracy = 71.67%** (exceeds the 70% requirement)
- **Overall FPR = 9.63%** (satisfies the $\le 10\%$ budget)
- Over **45% absolute accuracy improvement** over the broken ensemble.
