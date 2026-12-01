# FORENSIC VISION - System Architecture & Engineering Design

## 1. Overview
**FORENSIC VISION** is an explainable AI-powered media authenticity and manipulation analysis platform for images and video streams. The system operates on strict, transparent evidence aggregation rather than opaque black-box binary classification.

---

## 2. Core Architecture Pipeline

```
               [ User / Client Frontend (React + Vite + TS) ]
                                      │
                                 (HTTP / REST)
                                      ▼
                      [ FastAPI Backend Gateway ]
                                      │
                 ┌────────────────────┴────────────────────┐
                 ▼                                         ▼
      [ Image Validation Engine ]              [ Video Validation Engine ]
       - Extension Whitelist                    - Stream Header Check
       - File Size Boundary                     - Container / Codec Read
       - Dimension Thresholds                   - Multi-Frame Sampling
       - Variance & Blur Score                  - Solid Black/White Scan
       - Black / White Pixel Test               - Temporal Length Check
                 │                                         │
                 └────────────────────┬────────────────────┘
                                      │
                                      ▼
                           [ Scannability Gate ]
                     ┌────────────────┴────────────────┐
                     │                                 │
             [ UNSCANNABLE ]                   [ SCANNABLE ]
             - Reason generated                        │
             - Zero ML/forensic execution              ▼
                                            [ Content Analysis Layer ]
                                            ├── YOLO26 Multi-Class Detector
                                            │   (People, Animals, Vehicles, Objects)
                                            └── InsightFace Analyzer (buffalo_l)
                                                (Demographics: approximate_age,
                                                 appearance_based_gender_estimate)
                                                       │
                                                       ▼
                                            [ Non-Destructive Annotation ]
                                            - Copies image & renders bounding boxes
                                            - Persists to results/ & generates URL
                                                        │
                                                        ▼
                                            [ Phase 3: Global Forensic Analysis ]
                                            - Model: UnivFD (UniversalFakeDetect)
                                            - Backbone: Official CLIP ViT-L/14 (768-dim)
                                            - Head: Official Linear Probe (fc_weights.pth)
                                            - Scope: Whole-Image Generative Artifacts
                                            - Output: Synthetic vs Authentic Probabilities
                                                        │
                                                        ▼
                                            [ Phase 4: Local Forensic Localization ]
                                            - Model: TruFor (CVPR 2023)
                                            - Backbone: mit_b2 (RGB) + DnCNN (Noise)
                                            - Scope: Local Pixel Tampering / Forgery Splicing
                                            - Artifacts: Heatmap, Overlay, Mask, Reliability
                                            - Output: Suspicious Regions + Subject Overlap
                                                        │
                                                        ▼
                                            [ Phase 5: Temporal Video Forensics ]
                                            - Frame Sampling (~1 FPS, max 20, first/last)
                                            - Multi-Frame Tracking (IoU >= 0.20)
                                            - Anomaly Overlap Persistence
                                            - Consistency: STABLE / PERSISTENT / TRANSIENT
                                                        │
                                                        ▼
                                            [ Phase 6: Explainable Evidence Fusion ]
                                            - Normalized Summaries (Global, Local, Temporal, Subject, Quality)
                                            - Cases A-G Matrix (No score averaging)
                                            - Agreement States (STRONG, PARTIAL, CONFLICTING, INSUFFICIENT)
                                            - Categorical Confidence (HIGH, MEDIUM, LOW)
                                            - Explainable Audit Trail (decision_factors)
                                                        │
                                                        ▼
                                            [ Final Structured Assessment Report ]
```

---

## 3. Explainable Evidence Fusion Architecture (Phase 6)

### Multi-Model Synthesis Without Score Averaging
The Evidence Fusion Engine synthesizes independent forensic evidence vectors without collapsing them into artificial numerical averages:
1. **Global Whole-Image Synthetic Artifacts (UnivFD)**: Measures whole-image generative token distributions.
2. **Localized Pixel Manipulation & Splicing (TruFor)**: Measures sensor noise and spatial tampering anomalies.
3. **Temporal Multi-Frame Persistence**: Verifies whether localized or global anomalies recur persistently across video duration or are transient isolated spikes.
4. **Subject Attribution & Demographic Ethics**: Maps spatial overlap with detected people/objects using non-accusatory terminology (*"Forensic anomaly overlaps this tracked subject"*).
5. **Quality & Scannability Gating**: Adjusts confidence based on video frame sampling ratios, blur, and brightness.

---

## 4. Video Temporal Forensic Architecture (Phase 5)

### Pipeline Positioning
Video forensic analysis applies the comprehensive multi-model pipeline across deterministically sampled video frames and analyzes temporal persistence:

1. **Deterministic Uniform Sampling**:
   - Computes sampling timestamps at `VIDEO_FORENSIC_SAMPLE_FPS = 1.0` (default max 20 frames).
   - Mathematical guarantee that both the exact first frame ($t=0.0\text{s}$) and final frame are analyzed.
2. **Per-Frame Multi-Model Execution**:
   - **Quality & Scannability Gate**: Low-light, solid black/white, or unreadable frames are classified before inference.
   - **Content Analysis**: YOLO26 object detection + InsightFace facial demographic estimation.
   - **Global Forensics**: UnivFD ViT-L/14 whole-frame synthetic generation detection.
   - **Local Forensics**: TruFor dual-branch RGB/noise anomaly localization.
3. **Multi-Frame Subject Tracking**:
   - IoU-based tracking ($\text{IoU} \ge 0.20$) maintains identity across frames.
   - Computes temporal visibility, average confidence, aggregated demographic estimates, and localized anomaly overlap occurrences.
4. **Temporal Consistency Evaluation**:
   - Evaluates standard deviation across global and local anomaly scores.
   - Analyzes runs of consecutive suspicious frames ($\ge 2$ frames for `PERSISTENT`).
   - Classifies behavior into `STABLE`, `CHANGING`, `INTERMITTENT`, `PERSISTENT`, `TRANSIENT`, or `NONE`.
5. **Robust Non-Fatal Verdict Fusion**:
   - A single isolated anomalous frame is classified as `TRANSIENT` and yields `INDETERMINATE` with a cautionary note, preventing false-positive manipulation verdicts from single-frame video compression artifacts.

---

## 4. Global Forensic Analysis Architecture (Phase 3)

### Pipeline Positioning
Global forensic analysis operates after content and facial attribute extraction. It takes the **entire original image** (without cropping faces or subjects) and converts it into a normalized tensor representation.

### Preprocessing & Ingestion
1. **Color Space**: Converts BGR NumPy array to RGB without mutating the original upload.
2. **Resizing & Cropping**: Standard Bicubic interpolation to $224 \times 224$ pixels.
3. **Normalization**: Standard CLIP mean $\mu = [0.48145466, 0.4578275, 0.40821073]$ and standard deviation $\sigma = [0.26862954, 0.26130258, 0.27577711]$.
4. **Feature Extraction**: Evaluates global feature embeddings using pretrained Vision Transformer representations.
5. **Linear Classification Probe**: Maps $L_2$-normalized feature representations through a trained linear boundary layer:
   $$\text{logit} = x W^T + b$$
   $$P(\text{synthetic}) = \frac{1}{1 + e^{-\text{logit}}}$$
   $$P(\text{authentic}) = 1.0 - P(\text{synthetic})$$

### Configurable Threshold Strategy
- $P(\text{synthetic}) \ge 0.65 \implies \textbf{LIKELY\_AI\_GENERATED}$
- $P(\text{synthetic}) \le 0.35 \implies \textbf{LIKELY\_AUTHENTIC}$
- $0.35 < P(\text{synthetic}) < 0.65 \implies \textbf{INDETERMINATE}$

---

## 4. Key Design Principles
1. **Zero Hallucination & No Fabricated Scores**: When media is unscannable or models fail, the system outputs clear diagnostics without fabricating probabilities.
2. **Decoupled Model Adapters**: All models inherit from abstract base classes (`BaseDetector`, `BaseFaceAnalyzer`, `BaseForensicAnalyzer`, `BaseVideoAnalyzer`).
3. **Singleton Model Lifecycle**: Heavy neural network backbones are loaded once into memory upon server startup and reused across all requests.
4. **Ethical Demographic Naming**: Facial attributes use strictly qualified names: `approximate_age` and `appearance_based_gender_estimate`.
5. **Clear Forensic Scoping**: Global whole-image analysis clearly states its scope and explicitly distinguishes synthetic generation detection from localized manipulation detection.
