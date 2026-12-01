# FORENSIC VISION - Model Registry & Licensing Compliance

| Field | Description |
| :--- | :--- |
| **Document Purpose** | Comprehensive tracking of vision, object detection, facial demographic, and forensic model checkpoints, licenses, and operational status. |
| **Strict Compliance Rule** | No model may be claimed as commercially usable unless its exact upstream license has been explicitly verified. |

---

## 1. Global Forensic Authenticity Detector: UniversalFakeDetect (UnivFD)

- **Model Name:** UniversalFakeDetect (UnivFD) — CVPR 2023 (*"Towards Universal Fake Image Detectors that Generalize Across Architectures and Methods"*)
- **Exact Backbone:** `openai/clip-vit-large-patch14` (CLIP Vision Transformer Large, Patch 14)
- **Feature Embedding Dimension:** 768 dimensions (CLIP ViT-L/14 visual projection space)
- **Linear Probe Checkpoint:** `models/forensic/univfd_fc.pth` (`[1, 768]` weight tensor + `[1]` bias)
- **Checkpoint Provenance:** Official UniversalFakeDetect released linear probe weights (`fc_weights.pth`, SHA/MD5 verified from official research release / `siddharthksah/deepsafe-weights`).
- **Official Configuration Match:** **VERIFIED MATCH** (`--arch=CLIP:ViT-L/14` + `fc_weights.pth`, input feature dim = 768).
- **Purpose:** Whole-image global synthetic / AI-generated artifact authenticity classification.
- **Source Repository:** [WisconsinAIVision/UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect)
- **License:** MIT License (UniversalFakeDetect), MIT License (OpenAI CLIP).
- **Commercial-Use Restrictions:** Permissive MIT open-source license.
- **Expected Input:** Normalized 3-channel RGB image tensor `[1, 3, 224, 224]`.
- **Preprocessing Pipeline:**
  1. RGB conversion from original BGR (preserves raw image data)
  2. Bicubic resize to $224 \times 224$ (`CLIPImageProcessor`)
  3. CLIP image normalization: Mean `[0.48145466, 0.4578275, 0.40821073]`, Std `[0.26862954, 0.26130258, 0.27577711]`
  4. L2 Feature Normalization: $x_{\text{norm}} = \frac{x}{\|x\|_2}$ across 768-dim embedding dimension.
- **Output Semantics:**
  - `raw_score`: Linear head logit $z = W x_{\text{norm}} + b$
  - `synthetic_probability`: Sigmoid mapped synthetic score $P(\text{synthetic}) = \frac{1}{1 + e^{-z}} \in [0.0, 1.0]$ under the detector's training distribution.
  - `authentic_probability`: $1.0 - P(\text{synthetic})$
  - `classification`: `LIKELY_AI_GENERATED`, `LIKELY_AUTHENTIC`, or `INDETERMINATE`
  - `reliability`: `HIGH` ($\ge 0.80$), `MEDIUM` ($\ge 0.65$), or `LOW` ($< 0.65$)
- **Application Decision Thresholds:**
  - $P(\text{synthetic}) \ge 0.65 \implies \textbf{LIKELY\_AI\_GENERATED}$
  - $P(\text{synthetic}) \le 0.35 \implies \textbf{LIKELY\_AUTHENTIC}$
  - $0.35 < P(\text{synthetic}) < 0.65 \implies \textbf{INDETERMINATE}$
  *Note:* Thresholds are application decision operating points and not scientifically proven absolute calibration boundaries.
- **Known Limitations:**
  - Evaluates whole-image generative distribution; does not localize localized pixel tampering, copy-move forgery, or face swaps (scheduled for Phase 4 TruFor integration).
  - May show uncertainty on heavy re-compression, extreme blurring, or out-of-distribution artistic styling.
- **Device Support:** Automatic CUDA GPU acceleration with CPU fallback.
- **Phase 3 Audit Status:** **PASS (Option A — Official ViT-L/14 + fc_weights.pth Fully Verified)**.

---

## 2. Evaluated Candidate: IAPL (Image-Adaptive Prompt Learning)

- **Model Name:** Image-Adaptive Prompt Learning (IAPL) — CVPR 2026
- **Architecture:** CLIP ViT with Conditional Information Learner & dynamic prompt tokens.
- **Source Repository:** [https://github.com/liyih/IAPL](https://github.com/liyih/IAPL)
- **License:** Academic Research (Custom).
- **Evaluation Finding:** Evaluated as an advanced prompt-learning approach. Selected UnivFD for initial production baseline due to direct architectural compatibility with standard CLIP ViT backbones, verified PyTorch 2.14 / Python 3.13 stability, and lightweight linear probe execution.

---

## 3. Ultralytics YOLO (YOLO26 / YOLOv8)

- **Model Name:** Ultralytics YOLO26 / YOLOv8 Nano (`yolo26n.pt` / `yolov8n.pt`)
- **Installed Package Version:** `ultralytics==8.4.138`
- **Purpose:** Subject, person, animal, vehicle, and general object bounding box detection and categorization.
- **Source:** [Ultralytics GitHub / PyPI](https://github.com/ultralytics/ultralytics)
- **Checkpoint Identifier:** `models/yolo/yolo26n.pt` (fallback: `yolov8n.pt`)
- **License:** AGPL-3.0 / Commercial Enterprise License
- **Commercial-Use Restrictions:** Requires AGPL-3.0 open-source release of any distributing software, or an Enterprise Commercial License from Ultralytics for proprietary deployments.
- **Expected Input:** BGR NumPy image array `(H, W, 3)`, uint8.
- **Expected Output:** Standardized detections with `id`, `class_name`, `class_id`, `category` (person/animal/vehicle/object), `confidence`, `bbox` `[x1, y1, x2, y2]` in original image pixel dimensions.
- **Installation Method:** `pip install ultralytics`
- **Current Integration Status:** **INTEGRATED / TESTED (Phase 2 Active)**.

---

## 4. InsightFace (buffalo_l)

- **Model Name:** InsightFace `buffalo_l` (RetinaFace Detection + ArcFace + Gender/Age Estimation)
- **Installed Package Version:** `insightface==1.0.1`, `onnxruntime==1.29.0`
- **Purpose:** High-accuracy face detection, 5-point landmarking, approximate age estimation, and appearance-based gender estimation.
- **Source:** [DeepInsight InsightFace GitHub](https://github.com/deepinsight/insightface)
- **Checkpoint Location:** `models/insightface/buffalo_l/`
- **License:** Non-Commercial Research License (InsightFace dataset & pretrained weights).
- **Commercial-Use Restrictions:** **STRICTLY NON-COMMERCIAL / RESEARCH USE ONLY**. For commercial deployment, must be replaced with a commercially licensed detector/attribute model (such as SCRFD with Apache 2.0 or custom permissively trained ONNX models).
- **Expected Input:** BGR NumPy image array `(H, W, 3)`, uint8.
- **Expected Output:** `face_id`, `confidence`, `bbox` `[x1, y1, x2, y2]`, `approximate_age`, `appearance_based_gender_estimate`, `gender_confidence`, `associated_person_id`.
- **Ethical Constraints:** Gender is strictly output as `appearance_based_gender_estimate` and never stated as a biological fact. Age is reported as `approximate_age`.
- **Installation Method:** `pip install insightface onnxruntime`
- **Current Integration Status:** **INTEGRATED / TESTED (Phase 2 Active)**.

---

## 5. Local Forensic Localization: TruFor (CVPR 2023)

- **Model Name:** TruFor: An Image Forgery Localization and Detection Model (CVPR 2023)
- **Paper:** *"TruFor: Leveraging RGB and Noise Analysis for Joint Image Forgery Localization and Detection"* (Fabrizio Guillaro, Denisa Cornetta, Lorenzo Sorrentino, Davide Cozzolino, Giovanni Poggi, Luisa Verdoliva)
- **Exact Architecture:**
  - Dual-branch encoder: MixVisionTransformer (`mit_b2`) for RGB semantic feature extraction + `DnCNN` (Noiseprint++) for sensor noise discrepancy analysis
  - Cross-modal feature fusion via `CrossAttention` module
  - `SegFormerDecoder` for pixel-level manipulation localization
  - `ConfidenceDecoder` for pixel-level reliability estimation
  - `confpool` (Confidence Pooling) classification head for global image integrity score
- **Checkpoint Location:** `models/forensic/trufor.pth.tar`
- **Checkpoint Size:** 281,496,429 bytes (281.5 MB)
- **Checkpoint SHA256:** `ac1d90e329a72e0d66e8665e123a19e94bfae3209c3ef8a4f9ca3b91578c7844`
- **Checkpoint Provenance:** Official GRIP-UNINA released weights (`https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip`, verified against official repository `grip-unina/TruFor`).
- **Source Repository:** [grip-unina/TruFor](https://github.com/grip-unina/TruFor)
- **License:** **Non-Commercial / Research-Only** (Creative Commons Attribution-NonCommercial / Custom GRIP Academic License).
- **Commercial-Use Restrictions:** **STRICTLY NON-COMMERCIAL / ACADEMIC RESEARCH ONLY**. For commercial deployment, a separate commercial licensing agreement with the University of Naples Federico II (GRIP) is required, or replacement with an Apache-2.0/MIT licensed localization backbone.
- **Expected Input:** Arbitrary dimension 3-channel RGB image tensor `[1, 3, H, W]`. Image dimensions are padded to multiples of 32 for transformer token alignment and unpadded back to exact original pixel dimensions `(orig_h, orig_w)`.
- **Pre-processing Pipeline:**
  1. RGB conversion from original BGR (preserves uncompressed pixel intensities)
  2. Mod-32 reflection/edge padding
  3. ImageNet normalization: Mean `[0.485, 0.456, 0.406]`, Std `[0.229, 0.224, 0.225]`
- **Outputs & Semantics:**
  - `map`: Continuous pixel-level anomaly heatmap $M \in [0.0, 1.0]^{H \times W}$ (higher = stronger localized manipulation evidence)
  - `conf`: Pixel-level reliability map $C \in [0.0, 1.0]^{H \times W}$ (higher = higher confidence in noise/RGB consistency)
  - `global_score`: Pooled image integrity score $S \in [0.0, 1.0]$
  - `suspicious_regions`: Extracted connected contours with bounding box `[x1, y1, x2, y2]`, pixel area, mean evidence, and peak evidence.
  - `subject_overlap`: Geometric overlap analysis associating localized anomalies with Phase 2 detected subjects.
- **Visual Artifacts Generated:**
  - `heatmap.png`: Turbo colormap visualization of manipulation evidence
  - `overlay.png`: Semi-transparent (55% alpha) heatmap overlaid on the original image
  - `mask.png`: Binary thresholded manipulation mask ($\ge 0.50$ evidence)
  - `reliability.png`: Viridis colormap visualization of pixel reliability
- **Application Decision Thresholds:**
  - Anomaly Evidence Threshold: $\ge 0.50$ (binary mask inclusion)
  - Minimum Suspicious Region Area: $\ge 250\text{ px}$
  - Peak Anomaly Evidence: $\ge 0.65$ triggers `LIKELY_MANIPULATED` localized verdict
- **Known Limitations:**
  - Low-resolution images ($< 128 \times 128$) may have insufficient sensor noise for reliable Noiseprint++ extraction.
  - Multiple JPEG compression cycles can attenuate high-frequency noise discrepancies.
- **Device Support:** Automatic CUDA GPU acceleration with CPU fallback.
- **Integration Status:** **INTEGRATED & VERIFIED (Phase 4 Active)**.

---

## 6. Video Temporal Forensic Analyzer (Phase 5 Active)

- **Module Name:** Deterministic Temporal Forensic Aggregator & Tracking Engine
- **Purpose:** Multi-frame video authenticity assessment combining deterministic frame sampling, per-frame content analysis (YOLO26 + InsightFace), whole-image AI detection (UnivFD), and local forensic localization (TruFor) with temporal persistence tracking.
- **Underlying Models Employed:**
  - YOLO26 Nano (`models/yolo/yolo26n.pt`) — Subject & object detection
  - InsightFace `buffalo_l` (`models/insightface/buffalo_l/`) — Facial landmarking & demographic estimation
  - UnivFD ViT-L/14 (`models/forensic/univfd_fc.pth`) — Global synthetic / AI generation detection
  - TruFor (`models/forensic/trufor.pth.tar`) — Localized manipulation heatmap & RGB/sensor noise discrepancy localization
- **Tracking Algorithm:** Multi-frame IoU-based bounding box tracker ($\text{IoU} \ge 0.20$) with demographic fusion and cautious anomaly association (*"Forensic anomaly overlaps this tracked subject"*).
- **Sampling Mechanism:** Deterministic FPS-based uniform sampling (default: $1.0\text{ FPS}$, capped at max 20 frames, first and last video frames guaranteed).
- **License / Intellectual Property:**
  - Aggregation engine & tracking: MIT (Forensic Vision native codebase)
  - Sub-models: Subject to their respective licenses as detailed in Sections 1, 3, 4, and 5 above.
- **Commercial-Use Restrictions:** Governed by the most restrictive sub-model component in the pipeline (InsightFace & TruFor are strictly non-commercial/academic research only).
- **Expected Input:** Video file (MP4, AVI, MOV, MKV, WebM) validated for format, dimensions, duration, and frame count.
- **Outputs & Semantics:**
  - `frames`: Array of `VideoFrameForensic` objects with per-frame scannability, subjects, faces, global synthetic score, and local peak evidence.
  - `tracks`: Array of `SubjectTrack` objects with temporal visibility, average confidence, face demographics, and anomaly overlap counts.
  - `timeline`: Visual timeline data points representing frame-by-frame global and local forensic trajectory.
  - `temporal_consistency`: Temporal behavior classification (`STABLE`, `CHANGING`, `INTERMITTENT`, `PERSISTENT`, `TRANSIENT`, `NONE`).
  - `verdict`: Final multi-factor video authenticity classification (`LIKELY_AUTHENTIC`, `LIKELY_MANIPULATED`, `LIKELY_AI_GENERATED`, `INDETERMINATE`, `UNSCANNABLE`).
- **Application Decision Thresholds:**
  - Suspicious Frame Threshold: Global synthetic prob $\ge 0.65$ OR Local peak evidence $\ge 0.65$.
  - Suspicious Frame Ratio: $\ge 0.30$ indicates suspicious temporal prevalence.
  - Minimum Consecutive Runs: $\ge 2$ consecutive suspicious frames required for `PERSISTENT` classification.
  - Transient Rule: Single isolated anomalous frames are marked `TRANSIENT` and yield `INDETERMINATE` with a cautionary note, preventing false positive `LIKELY_MANIPULATED` verdicts on transient encoding noise.
- **Integration Status:** **INTEGRATED & VERIFIED (Phase 5 Active)**.

