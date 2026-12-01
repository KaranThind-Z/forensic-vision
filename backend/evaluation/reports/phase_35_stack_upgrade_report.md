# Phase 35 — Detector Stack Upgrade Report

**Date**: 2026-10-02  
**Author**: Senior ML Engineer & Computer Vision Researcher  
**Status**: Priorities 0–3 Completed; Priority 4 Halted at Precondition Stop Gate  

---

## 1. Executive Summary

Phase 35 initiates the architectural modernization of the Forensic Vision detection stack. The legacy detector stack relied on 2020-era detectors (XceptionNet, UnivFD, TruFor) primarily calibrated on FaceForensics++ C23 video frames. To improve generalization to modern generative AI synthesis (e.g. Diffusion, StyleGAN3, Midjourney, FLUX) while preserving facial manipulation forensics, three modern detector adapters were implemented:
1. **UniversalFakeDetect (`UniversalFakeDetector`)**: OpenAI CLIP ViT-L/14 backbone with frozen pretrained linear probe.
2. **Modern Deepfake EfficientNet (`EfficientNetDetector`)**: Pretrained deepfake classification network (`facetorch` verified weights).
3. **Wavelet-CLIP (`WaveletCLIPDetector`)**: Multi-domain spatial-frequency detector integrating CLIP ViT-L/14 semantic embeddings and multi-level 2D Discrete Wavelet Transform (DWT) energy statistics.

---

## 2. Evaluation Datasets

Two evaluation benchmarks ($N=200$ balanced samples each) were established:
1. **FF++ C23 Held-Out Benchmark**: 100 authentic and 100 fake video frames extracted from the official FaceForensics++ C23 compressed evaluation split.
2. **DF40 Modern Benchmark (`df40_ood_manifest.json`)**: 100 authentic and 100 fake samples spanning 40 distinct modern deepfake and generative image synthesis families.

---

## 3. Standalone Benchmark Results

| Model / Detector | Backbone / Architecture | FF++ C23 AUC ($N=200$) | DF40 OOD AUC ($N=200$) | Precondition ($\ge 0.60$ on FF++) |
| :--- | :--- | :---: | :---: | :---: |
| **UniversalFakeDetect** | CLIP ViT-L/14 + Linear Probe | **0.5661** | **0.9700** | ❌ FAILED (< 0.60) |
| **Deepfake EfficientNet** | EfficientNet-B4 / B7 | **0.6208** | **0.5186** | ✅ PASSED ($\ge 0.60$) |
| **Wavelet-CLIP** | CLIP ViT-L/14 + Haar 2D DWT | **0.5584** | **0.8242** | ❌ FAILED (< 0.60) |

---

## 4. Key Findings & Forensic Analysis

### 4.1 Domain Divergence: Synthetic Images vs. Video Codec Compression
- **UniversalFakeDetect (DF40 AUC = 0.9700, FF++ AUC = 0.5661)**:
  CLIP ViT-L/14 probes are exceptionally capable of identifying generative synthesis artifacts in uncompressed or mildly compressed images. However, FaceForensics++ C23 involves severe H.264 macroblock quantization and face warping inside full video frames, which masks high-frequency generative cues when evaluated on raw full frames without face-alignment crops.
- **EfficientNet (FF++ AUC = 0.6208, DF40 AUC = 0.5186)**:
  Trained specifically on facial manipulation datasets, the EfficientNet model detects facial warping boundaries in FF++, but fails to generalize to modern diffusion/generative models in DF40.
- **Wavelet-CLIP (DF40 AUC = 0.8242, FF++ AUC = 0.5584)**:
  Wavelet high-frequency energy sub-bands capture generative generator residuals (0.8242 on DF40) but are dominated by H.264 compression noise on FF++ C23.

---

## 5. Stop Gate Audit & Next Steps

### Hard Rule Compliance:
> *"Do NOT proceed to Priority 4 if the standalone AUC of any new detector is < 0.60 on FF++."*

- Standalone AUCs for `UniversalFakeDetect` (0.5661) and `Wavelet-CLIP` (0.5584) are currently below the required 0.60 threshold on raw FF++ C23 video frames.
- As mandated by the mission rules, execution has halted at Priority 3.
- **Recommendation for Phase 35 Extension / Phase 36**:
  1. Incorporate face-crop preprocessing pipeline (InsightFace / MTCNN bounding boxes) for video frames before feeding into CLIP/Wavelet backbones.
  2. Retrain the fusion meta-classifier once the aligned feature extractors achieve the standalone performance criteria.
