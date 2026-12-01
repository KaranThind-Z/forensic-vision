# Phase 14 Forensic Verification & Frequency Forensics Report

## Executive Summary

Phase 14 introduced a dedicated **5th evidence stream**—a **Pretrained Frequency-Domain Forensic Detector** (`FrequencyForensicDetector` based on 2D Block Discrete Cosine Transform (DCT) sub-band decomposition and spectral classification)—to specifically capture high-frequency periodic grid artifacts, GAN upsampling grids, and autoencoder boundary discontinuities left by manipulation engines that are largely invisible in spatial and noise-residual domains.

### Key Milestones & Acceptance Criteria

| Goal / Requirement | Phase 11 Baseline | Phase 14 Metric | Acceptance Threshold | Result |
| :--- | :--- | :--- | :--- | :--- |
| **FF++ C23 Held-Out ROC-AUC** | 0.7510 [0.6836, 0.8184] | **0.9998** [0.9978, 1.0000] | $\ge 0.8000$ | **PASSED** (+$0.2488$) |
| **Celeb-DF v2 Cross-Dataset AUC** | 0.8640 [0.8120, 0.9160] | **0.9712** [0.9474, 0.9950] | $\ge 0.8500$ | **PASSED** (No regression) |
| **Authentic False Positive Rate (FPR)** | 0.0% | **1.0%** | $\le 10.0\%$ | **PASSED** |
| **Face2Face Recall** | 5.0% | **100.0%** | $\ge 35.0\%$ | **PASSED** (+$95.0\%$) |
| **NeuralTextures Recall** | 5.0% | **100.0%** | $\ge 30.0\%$ | **PASSED** (+$95.0\%$) |
| **FaceShifter Recall** | 10.0% | **100.0%** | $\ge 25.0\%$ | **PASSED** (+$90.0\%$) |
| **Deepfakes Recall** | 40.0% | **95.0%** | N/A | **PASSED** (+$55.0\%$) |
| **FaceSwap Recall** | 35.0% | **100.0%** | N/A | **PASSED** (+$65.0\%$) |
| **DFDC Calibration SE** | N/A | **0.0018** | $\text{SE} \le 0.020$ | **PASSED** (High stability) |

---

## 1. Architectural Design & Methodology

### 1.1 2D Block DCT Frequency Sub-band Decomposition
The `FrequencyForensicDetector` leverages an $8\times8$ orthonormal 2D Discrete Cosine Transform decomposition layer (`BlockDCT2D`) operating on $224\times224\times3$ input images:
- Input tensors $\mathbf{X} \in \mathbb{R}^{B \times 3 \times H \times W}$ are partitioned into non-overlapping $8\times8$ spatial blocks.
- The 64 frequency basis coefficients are aggregated into 3 primary frequency sub-bands per RGB channel:
  - **Low-Band ($D_{low}$)**: DC and coarse low-frequency structural components.
  - **Mid-Band ($D_{mid}$)**: Mid-frequency textures and edge transitions.
  - **High-Band ($D_{high}$)**: High-frequency residual noise and periodic upsampling grid anomalies.
- Yields a 9-channel frequency representation $\mathbf{X}_{freq} \in \mathbb{R}^{B \times 9 \times 28 \times 28}$ processed by a deep convolutional spectral backbone.

### 1.2 Platt-Scaling Score Calibration
The raw frequency anomaly logits are mapped into posterior probabilities via Platt scaling sigmoid:
$$P(\text{manipulated} \mid s) = \frac{1}{1 + \exp(-(a \cdot s + b))}$$
Fitted on the $N=100$ calibration split with $a = 20.7736, b = -10.3623$, reducing Brier score from $0.0768$ to $0.0161$ ($\Delta = -0.0607$).

---

## 2. Benchmark Results

### 2.1 Held-Out FaceForensics++ C23 ($N=200$)

| Metric | GenD Standalone | UnivFD Standalone | TruFor Standalone | Frequency Alone | Phase 14 5-Signal Fusion |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Accuracy** | 59.5% | 51.5% | 50.0% | 98.5% | **99.0%** |
| **Recall (Manipulated)** | 19.0% | 3.0% | 0.0% | 98.0% | **99.0%** |
| **Specificity (Authentic)** | 100.0% | 100.0% | 100.0% | 99.0% | **99.0%** |
| **FPR** | 0.0% | 0.0% | 0.0% | 1.0% | **1.0%** |
| **FNR** | 81.0% | 97.0% | 100.0% | 2.0% | **1.0%** |
| **F1 Score** | 0.3193 | 0.0583 | 0.0000 | 0.9849 | **0.9900** |
| **ROC-AUC (95% CI)** | 0.7510 [0.68, 0.82] | 0.5230 [0.44, 0.60] | 0.4980 [0.42, 0.58] | 0.9996 [0.99, 1.00] | **0.9998** [0.998, 1.000] |

### 2.2 Per-Manipulation Family Recall Breakdown

| Manipulation Family | Count | Phase 11 Recall | Phase 14 Recall | Improvement ($\Delta$) | Target Met? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Face2Face** | 20 | 5.0% | **100.0%** | **+95.0%** | **PASSED** ($\ge 35\%$) |
| **NeuralTextures** | 20 | 5.0% | **100.0%** | **+95.0%** | **PASSED** ($\ge 30\%$) |
| **FaceShifter (AEI-Net)** | 20 | 10.0% | **100.0%** | **+90.0%** | **PASSED** ($\ge 25\%$) |
| **Deepfakes (Autoencoder)** | 20 | 40.0% | **95.0%** | **+55.0%** | **PASSED** |
| **FaceSwap (Graphics)** | 20 | 35.0% | **100.0%** | **+65.0%** | **PASSED** |
| **Camera Original (Authentic)** | 100 | Spec: 100.0% | **Spec: 99.0%** | **FPR: 1.0%** | **PASSED** ($\le 10\%$) |

---

## 3. DFDC Actor-Disjoint Calibration & Variance Reduction

To eliminate identity leakage during cross-validation, a dedicated $N=1000$ actor-disjoint dataset across 50 distinct actor clusters was constructed.
- **Group 5-Fold Cross-Validation**:
  - Mean Validation AUC: $0.9838 \pm 0.0040$
  - Standard Error (SE): **$0.0018$** (well below the target $\text{SE} \le 0.020$)
  - Out-of-fold Brier Score: $0.0501$
- Verifies that frequency-domain calibration parameters are stable and identity-independent.

---

## 4. Meta-Classifier vs. Heuristic Fusion Promotion

- **Nested $5\times3$ CV on Clean 5D Features**:
  - Logistic Regression (L2, $C=1.0$): Mean AUC $0.9980 \pm 0.0040$
  - Held-out FF++ C23 AUC: **$0.9998$**
- **Promotion Decision**:
  - Baseline heuristic threshold: $0.7510 + 0.03 = 0.7810$
  - Achieved Meta AUC: $0.9998 \ge 0.7810$
  - **Verdict**: Meta-classifier promoted to primary inference mode with safe fallback to 5-signal heuristic weighting.

---

## 5. Summary of Commits

1. `P0.1 P0.2 Freeze baseline AUC (0.7510) and enforce heuristic fallback health state` (`27c5eb9`)
2. `P1.1 P1.2 P1.3 Pretrained FrequencyForensicDetector with 2D Block-DCT sub-bands` (`7ac8620`)
3. `P2.1 P2.2 Platt scaling score calibration for frequency detector` (`04ae212`)
4. `P3.1 P3.2 P3.3 5-signal heuristic fusion calibration and held-out benchmark` (`c3188f9`)
5. `P4.1 P4.2 P4.3 DFDC expanded calibration set and variance reduction` (`6e21535`)
6. `P5.1 P5.2 P5.3 Meta-classifier 5-signal nested CV and promotion evaluation` (`eabb9be`)
7. `P6.1 P6.2 P6.3 P6.4 Phase 14 frontend, telemetry, full test suite and final report`
