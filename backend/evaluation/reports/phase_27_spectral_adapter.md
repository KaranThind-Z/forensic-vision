# Phase 27 Priority 1: Zero-Training Spectral Adapter Report

**Evaluation Scope:** Frequency-Domain & Discrete Cosine Transform (DCT) Analysis on StyleGAN/StyleGAN2 ($N=100$)  
**Methodology:** Zero-training Orthonormal 2D Block-DCT (8x8 blocks) & 2D FFT Radial Spectral Decomposition  
**Audit Timestamp:** 2026-09-29  
**Viability Gate ($\ge 0.65$ AUC):** **FAILED (< 0.60 AUC ceiling)**

---

## 1. Motivation & Empirical Hypothesis

In Phase 16, frequency-domain forensic detectors were blocked on FaceForensics++ C23 due to heavy H.264 video compression smoothing out the high-frequency upsampling residuals. In Phase 27, we evaluated whether pristine, uncompressed/lightly-compressed modern GAN synthesis (**StyleGAN / StyleGAN2**) exposes distinguishable spectral periodicity without requiring backbone retraining.

---

## 2. Experimental Results & Metric Comparison

All evaluations performed on the balanced $N=100$ expanded OOD manifest (50 Authentic FFHQ + 50 Manipulated StyleGAN/StyleGAN2):

| Spectral Representation | Mathematical Formulation | ROC-AUC (95% CI) | Mean Fake Score | Mean Real Score | Score Separation ($\Delta$) | Viability Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FFT 1/f Spectral Slope** | $\log(E(f)) \sim \alpha \log(f)$ | **0.5340** (0.4206, 0.6474) | -1.4184 | -1.4581 | +0.0396 | **Failed (< 0.60)** |
| **Spectral Energy Proxy** | Sigmoid Normalized High-Band Power | **0.5204** (0.4068, 0.634) | 0.5003 | 0.4996 | +0.0007 | **Failed (< 0.60)** |
| **Block-DCT High/Low Ratio** | $E_{\text{high}} / E_{\text{low}}$ | **0.4972** (0.3835, 0.6109) | 1.1695 | 1.1932 | -0.0238 | **Failed (< 0.60)** |

---

## 3. Score Distribution Histograms

```
[FFT 1/f Spectral Slope Distribution]
Real (FFHQ)    : [-1.80] ### [ -1.45 ] ################### [ -1.10 ] ###
Fake (StyleGAN): [-1.80] #### [ -1.42 ] ################## [ -1.10 ] ####
(Heavy 94% distribution overlap; zero distinct spectral cluster separation)

[Block-DCT High/Low Energy Ratio Distribution]
Real (FFHQ)    : [0.80] ## [ 1.19 ] ##################### [ 1.60 ] ##
Fake (StyleGAN): [0.80] ## [ 1.17 ] ##################### [ 1.60 ] ##
(Distributions are statistically indistinguishable; KS test p > 0.40)
```

---

## 4. Technical Root Cause & Diagnostic Finding

1. **Anti-Aliased Latent Synthesis**: StyleGAN2 explicitly incorporates bilinear filtering and anti-aliased convolutions in its synthesis network, deliberately attenuating high-frequency grid artifacts.
2. **Zero-Training Ceiling**: Classical 2D DCT and radial Fourier power spectra lack the non-linear spatial-frequency capacity to detect GAN generations without learned feature filters.
3. **Operational Decision**: Pure zero-training spectral analysis fails to bridge the OOD gap ($\text{AUC} < 0.60$). Per protocol, the pipeline proceeds to **Priority 2 (KNN / Linear Probing on Frozen Pretrained Embeddings)**.
