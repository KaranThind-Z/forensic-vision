# ZERO-TRAINING DETECTOR INTEGRATION PLAN

## Executive Summary
This document provides a factual, architectural blueprint for integrating validated **Zero-Training / Zero-Fine-Tuning deepfake detectors** into the Forensic Vision production platform.

All recommendations adhere strictly to the **Production Safety Freeze**: no production code has been or will be altered in this evaluation phase. This plan outlines how candidates can be integrated into future phases without retraining, fine-tuning, or disrupting existing API contracts.

---

## 1. Validated Candidate Profiles

### Candidate 1: GenD (CLIP ViT-L/14)
- **Modality**: Image / Video Frame Extraction.
- **Key Empirical Strengths**:
  - **Zero False Positives on Compressed C23 Media** ($0.0\%$ FP rate, $100\%$ Specificity).
  - **High Signal Separation** on generative deepfakes (scores up to $0.9809$, ROC-AUC $0.7250$).
  - **Published Cross-Dataset Generalization**: Evaluated on 14 independent benchmarks with $91.2\%$ Celeb-DF AUC.
  - **True Zero-Training**: Uses official `yermandy/GenD_CLIP_L_14` Hugging Face weights.
- **Resource Footprint**:
  - Model disk size: $1.21\text{ GB}$.
  - Memory consumption: $\approx 1.8\text{ GB RAM}$.
  - CPU inference latency: $\approx 610\text{ ms}$ per sample ($16$ frames).
- **Integration Complexity**: **Low** (Clean PyTorch + Hugging Face Transformers interface).

### Candidate 2: NPR (Neighboring Pixel Relationships)
- **Modality**: Image / Video Frame Extraction.
- **Key Empirical Strengths**:
  - **Zero False Positives on Compressed C23 Media** ($0.0\%$ FP rate, $100\%$ Specificity).
  - **Ultra-Lightweight & Fast**: Model size is only **5.84 MB**, CPU inference latency $\approx 35\text{ ms}$ per video.
  - **Published Cross-Dataset Generalization**: $92.2\%$ average accuracy across 28 generative GAN & diffusion architectures.
- **Resource Footprint**:
  - Model disk size: $5.84\text{ MB}$.
  - Memory consumption: $\approx 80\text{ MB RAM}$.
  - CPU inference latency: $\approx 35\text{ ms}$ per sample.
- **Integration Complexity**: **Very Low** (Pure PyTorch, minimal dependencies).

### Candidate 3: FTCN (Fully Temporal Convolution Network)
- **Modality**: Multi-Frame Video Sequence (32 frames).
- **Key Strengths**:
  - Eliminates spatial shortcut bias via $1 \times 1$ spatial convolutions and 3D temporal modeling.
  - Published cross-dataset: $98.8\%$ DeeperForensics, $86.9\%$ Celeb-DF.
- **Resource Footprint**:
  - Model disk size: $59.2\text{ MB}$.
  - Memory consumption: $\approx 350\text{ MB RAM}$.
  - CPU inference latency: $\approx 850\text{ ms}$ per 32-frame clip.
- **Integration Complexity**: **Moderate** (Requires aligned temporal sequence batching).

---

## 2. Evaluation of Architectural Options

| Architectural Option | Description | Forensic Feasibility | Production Risk | Recommendation Status |
| :--- | :--- | :--- | :--- | :--- |
| **OPTION A: Status Quo** | Retain existing UnivFD + TruFor pipeline without changes. | **Poor** (Leaves the 100% FP C23 compression vulnerability unresolved). | None | **Rejected** |
| **OPTION B: Direct Replacement** | Replace TruFor or UnivFD entirely with GenD. | **Moderate** (Improves specificity dramatically, but removes localized spatial heatmap generation). | High (Alters explainability outputs). | **Rejected for Phase 11** |
| **OPTION C: Independent Evidence Source** | Add GenD as an independent semantic evidence stream (`evidence_gend`). | **High** (Preserves existing pipeline while providing high-specificity corroboration). | Very Low | **Recommended Step 1** |
| **OPTION D: Multi-Detector Fusion Integration** | Integrate GenD (Semantic), NPR (Ultra-fast screening), and FTCN (Temporal) into the Evidence Fusion Engine. | **Optimal** (Orthogonal coverage: high-level semantics + low-level residuals + temporal motion). | Controlled | **Recommended Target Architecture** |

---

## 3. Step-by-Step Implementation Roadmap for Future Deployment

```
+-----------------------------------------------------------------------------------+
|                        PHASED INTEGRATION ARCHITECTURE                            |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|  [ Media Input (Image / Video) ]                                                  |
|              │                                                                    |
|              ├──► [ YOLO26 Face Detector ]                                        |
|              │          │                                                         |
|              │          ├──► [ NPR Filter (5.8MB, 35ms) ] ──► Fast Anomaly Check   |
|              │          ├──► [ GenD Adapter (1.2GB) ]     ──► Semantic Confidence |
|              │          ├──► [ UnivFD Global ]            ──► Global Embedding    |
|              │          ├──► [ TruFor Local ]             ──► Noise Anomaly Map   |
|              │          └──► [ FTCN / Video Temporal ]    ──► Temporal Coherence  |
|              │                                                                    |
|              ▼                                                                    |
|  [ Evidence Fusion Engine (Calibration Gated) ]                                   |
|              │                                                                    |
|              ├── Gating Rule: If Video Codec == H.264/C23 & TruFor Anomaly High   |
|              │   but GenD == 0.0 & Temporal == 0.0 -> Mitigate Compression FP     |
|              ▼                                                                    |
|  [ Final Calibrated Verdict + Explainable Forensic Report ]                       |
|                                                                                   |
+-----------------------------------------------------------------------------------+
```

### Stage 1: Register Zero-Training Adapters in Service Registry
1. Place validated adapters under `backend/app/models/zero_training/`:
   - `gend_detector.py`
   - `npr_detector.py`
2. Maintain identical API contracts and serialization schemas.

### Stage 2: Introduce Compression-Resilient Evidence Stream
In `backend/app/services/image_service.py` and `video_service.py`:
- Add `gend_score` and `npr_score` as non-breaking metadata fields in the forensic analysis response:
```json
{
  "semantic_anomaly_evidence": {
    "gend_score": 0.0000,
    "gend_confidence": 0.99,
    "model": "GenD_CLIP_L_14"
  },
  "subpixel_residual_evidence": {
    "npr_score": 0.0000,
    "model": "NPR_ResNet50"
  }
}
```

### Stage 3: Evidence Fusion Compression-Aware Gating
Update `EvidenceFusionEngine` rule weights:
- When media is identified as compressed video ($C23/C40$), weight GenD semantic scores higher than uncalibrated TruFor local noiseprint anomalies.
- If TruFor flags an anomaly but GenD score is $0.0000$ and temporal analysis shows no flickering, reduce the probability of manipulation to prevent false alarms on compressed camera footage.

---

## 4. Verification & Validation Protocol
Prior to any production rollout:
1. **Pilot Re-Evaluation**: Validate that C23 pilot overall accuracy increases from $50.0\%$ to $> 75.0\%$.
2. **Held-Out Benchmark Validation**: Evaluate against the full 145-sample FaceForensics++ C23 held-out dataset.
3. **Regression Testing**: Ensure all existing Phase 10 API unit tests and integration tests pass with $100\%$ compliance.
