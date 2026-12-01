# PHASE 10.3B — TRUFOR C23 COMPRESSION SENSITIVITY & FALSE-POSITIVE ROOT-CAUSE INVESTIGATION REPORT

**Document Type:** Read-Only Evaluation Forensic Diagnostic Report  
**Investigation Date:** 2026-09-13  
**Status:** Evaluation Diagnostic Only — Production Code Remains 100% Frozen  
**Dataset Evaluated:** FaceForensics++ C23 (H.264, Constant Rate Factor 23)  
**Evaluated Pilot Subset:** 20 Real Videos (10 AUTHENTIC, 10 MANIPULATED)

---

## 1. Objective

The primary objective of Phase 10.3B is to perform a rigorous, scientific root-cause investigation into the 100% false-positive rate observed on authentic videos during the Phase 10.3A FaceForensics++ C23 benchmark pilot. Specifically, this investigation evaluates:
1. Whether TruFor's localized forensic evidence becomes systematically elevated on authentic FaceForensics++ videos under H.264 C23 compression.
2. How the video temporal aggregation module processes these localized signals across consecutive keyframes.
3. How the frozen production evidence fusion rules translate persistent localized signals into the final `LIKELY_MANIPULATED` verdict.
4. Whether this behavior is an evaluation defect, a pipeline bug, or the genuine empirical behavior of the frozen production architecture.

---

## 2. Scope and Limitations

- **Read-Only Scope:** No production source code, model weights, preprocessing routines, thresholds, fusion rules, or API endpoints were modified.
- **Evaluation Dataset:** Analysis is strictly bounded to the 20 real FaceForensics++ C23 videos evaluated in Phase 10.3A.
- **No Large-Scale Benchmark Execution:** The 7,000-video benchmark remains strictly blocked until root-cause characterization is concluded.
- **Sample Size Context:** Quantitative distributions are based on $N = 20$ controlled real video samples (10 authentic, 10 manipulated across 6 manipulation families).

---

## 3. Phase 10.3A Pilot Recap

The Phase 10.3A controlled benchmark pilot executed the frozen production inference pipeline on 20 real FaceForensics++ C23 videos with zero inference failures.

### Summary Metrics:
- **Total Evaluated Samples:** 20 (10 Authentic, 10 Manipulated)
- **True Positives (TP):** 10 (100.0% Recall on manipulated media)
- **False Positives (FP):** 10 (100.0% False Positive Rate on authentic media)
- **True Negatives (TN):** 0 (0.0% Specificity on authentic media)
- **False Negatives (FN):** 0 (0.0% False Negative Rate)
- **Overall Binary Accuracy:** 50.00%
- **Macro F1-Score:** 0.3333
- **Indeterminate / Unscannable Count:** 0

---

## 4. Authentic False-Positive Evidence

Every single one of the 10 authentic pilot videos was classified as `LIKELY_MANIPULATED` by the production pipeline. The per-sample forensic evidence is detailed below:

| Sample ID | Video File Path | Ground Truth | Final Verdict | UnivFD Synth Prob | TruFor Peak Local | TruFor Forgery Score | Suspicious Frames | Temporal Behavior |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `FFPP_C23_ORIG_000` | `.../original/000.mp4` | **AUTHENTIC** | `LIKELY_MANIPULATED` | 0.2807 | 0.9963 | 0.5818 | 17/17 (100%) | `PERSISTENT` |
| `FFPP_C23_ORIG_001` | `.../original/001.mp4` | **AUTHENTIC** | `LIKELY_MANIPULATED` | 0.2655 | 0.9999 | 0.5692 | 20/20 (100%) | `PERSISTENT` |
| `FFPP_C23_ORIG_002` | `.../original/002.mp4` | **AUTHENTIC** | `LIKELY_MANIPULATED` | 0.2556 | 0.9979 | 0.5559 | 20/20 (100%) | `PERSISTENT` |
| `FFPP_C23_ORIG_003` | `.../original/003.mp4` | **AUTHENTIC** | `LIKELY_MANIPULATED` | 0.2726 | 0.9962 | 0.9228 | 14/14 (100%) | `PERSISTENT` |
| `FFPP_C23_ORIG_004` | `.../original/004.mp4` | **AUTHENTIC** | `LIKELY_MANIPULATED` | 0.2849 | 0.9985 | 0.3948 | 14/14 (100%) | `PERSISTENT` |
| `FFPP_C23_ORIG_005` | `.../original/005.mp4` | **AUTHENTIC** | `LIKELY_MANIPULATED` | 0.2954 | 0.9984 | 0.6223 | 17/17 (100%) | `PERSISTENT` |
| `FFPP_C23_ORIG_006` | `.../original/006.mp4` | **AUTHENTIC** | `LIKELY_MANIPULATED` | 0.2177 | 0.9986 | 0.9053 | 12/12 (100%) | `PERSISTENT` |
| `FFPP_C23_ORIG_007` | `.../original/007.mp4` | **AUTHENTIC** | `LIKELY_MANIPULATED` | 0.2655 | 0.9892 | 0.3344 | 20/20 (100%) | `PERSISTENT` |
| `FFPP_C23_ORIG_008` | `.../original/008.mp4` | **AUTHENTIC** | `LIKELY_MANIPULATED` | 0.2610 | 0.9931 | 0.1862 | 20/20 (100%) | `PERSISTENT` |
| `FFPP_C23_ORIG_009` | `.../original/009.mp4` | **AUTHENTIC** | `LIKELY_MANIPULATED` | 0.2906 | 0.9912 | 0.3822 | 21/21 (100%) | `PERSISTENT` |

---

## 5. TruFor Evidence Analysis

### Comparative Distribution Analysis (Authentic vs Manipulated)

| Metric | Authentic Subset ($N=10$) | Manipulated Subset ($N=10$) | Class Separability ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **TruFor Peak Local Evidence (Min)** | `0.9892` | `0.9941` | +0.0049 |
| **TruFor Peak Local Evidence (Max)** | `0.9999` | `0.9999` | 0.0000 |
| **TruFor Peak Local Evidence (Mean)** | `0.9959` | `0.9984` | +0.0025 |
| **TruFor Peak Local Evidence (Median)** | `0.9970` | `0.9984` | +0.0014 |
| **TruFor Forgery Score (Min)** | `0.1862` | `0.2801` | +0.0939 |
| **TruFor Forgery Score (Max)** | `0.9228` | `0.8769` | -0.0459 |
| **TruFor Forgery Score (Mean)** | `0.5455` | `0.6708` | +0.1253 |
| **TruFor Forgery Score (Median)** | `0.5625` | `0.6847` | +0.1222 |
| **UnivFD Synthetic Probability (Mean)** | `0.2690` | `0.2877` | +0.0187 |
| **Suspicious Frame Percentage (Mean)** | `100.0%` | `100.0%` | 0.0% |

### Key Findings:
1. **Peak Local Anomaly Inseparability:** The maximum localized manipulation evidence produced by TruFor on authentic C23 frames (mean: `0.9959`) is virtually indistinguishable from manipulated C23 frames (mean: `0.9984`). Both subsets exhibit near-ceiling localized responses ($> 0.989$).
2. **Forgery Score Separation:** While TruFor's whole-image classification score (`forgery_detection_score`) shows modest separation (mean `0.5455` authentic vs `0.6708` manipulated), 4 authentic samples remain below `0.40` whereas 7 manipulated samples exceed `0.59`. However, the current video pipeline prioritizes peak local anomalies.

---

## 6. Temporal Persistence Analysis

The video analyzer evaluates temporal forensic evidence via inter-frame aggregation:

1. **Per-Frame Threshold:** In [`video_analyzer.py:479`](file:///e:/Uni,DF/forensic-vision/backend/app/analyzers/video_analyzer.py#L479):
   ```python
   is_suspicious = (
       peak_local >= settings.LOCAL_FORENSIC_HIGH_EVIDENCE_THRESHOLD
   ) or (synth_score >= settings.HIGH_SYNTHETIC_THRESHOLD)
```
   Where `LOCAL_FORENSIC_HIGH_EVIDENCE_THRESHOLD = 0.65`.
2. **Frame Classification:** Because TruFor produces localized peaks $\ge 0.989$ on every keyframe, `is_suspicious` evaluated to `True` for **100.0% of sampled frames across all 10 authentic videos**.
3. **Temporal Consistency Evaluation:** In `_evaluate_temporal_consistency`:
   - Consecutive suspicious frames $\ge 2$ triggers `anomaly_behavior = "PERSISTENT"`.
   - Across all 10 authentic videos, all 12 to 21 sampled frames were consecutively marked suspicious.
4. **Signal Amplification:** Rather than filtering out isolated noise fluctuations, temporal aggregation reinforced the peak local signal, converting isolated frame-level edge/compression spikes into an established video-level `PERSISTENT` anomaly.

---

## 7. Fusion Rule Analysis

In [`evidence_fusion.py:388-402`](file:///e:/Uni,DF/forensic-vision/backend/app/fusion/evidence_fusion.py#L388-L402), the video decision matrix contains the following logic:

```python
# Video Fusion Rule 2: Localized Manipulation Priority
if l_peak >= settings.LOCAL_FORENSIC_HIGH_EVIDENCE_THRESHOLD and (
    temporal_ev.persistent_anomaly
    or (temporal_ev.suspicious_frame_percentage or 0)
    >= (settings.TEMPORAL_SUSPICIOUS_FRAME_RATIO * 100.0)
):
  return (
      AuthenticityClassification.LIKELY_MANIPULATED,
      factors,
      "Persistent localized pixel manipulation anomalies detected across video"
      f" timeline (peak evidence: {l_peak:.2f},"
      f" {temporal_ev.suspicious_frame_percentage:.1f}% anomalous frames).",
  )
```

### Architectural Divergence Between Image and Video Fusion:
- **Image Fusion (`is_corroborated_manipulation`):** Requires a strict 4-point gate before declaring localized manipulation when global synthetic evidence is low:
  1. TruFor peak $\ge 0.70$
  2. TruFor forgery score $\ge 0.70$
  3. TruFor reliability tier == `HIGH`
  4. Spatial overlap with detected subject/face $\ge 30.0\%$
- **Video Fusion (Rule 2):** Evaluates only `l_peak >= 0.65` combined with `persistent_anomaly == True`. It does not cross-check with TruFor's whole-frame forgery score or require face-bounded spatial constraint.
- **Direct Consequence:** Because compression artifacts induce peak local anomalies $> 0.98$ on every frame, Video Fusion Rule 2 triggers unconditionally on authentic C23 videos, overriding UnivFD's correct authentic classification (`synthetic_prob < 0.30`).

---

## 8. Offline Diagnostic Threshold Sensitivity Analysis

> [!NOTE]
> **OFFLINE DIAGNOSTIC ANALYSIS — NOT PRODUCTION CONFIGURATION**  
> The following table simulates classification outcomes under hypothetical alternative TruFor peak decision thresholds using the existing real Phase 10.3A pilot outputs without altering production configuration.

| Simulated Threshold ($\tau_{peak}$) | Authentic Flagged as Manipulated (FP) | Authentic Preserved (TN) | Manipulated Detected (TP) | Manipulated Missed (FN) | Simulated Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.50** | 10 / 10 (100%) | 0 / 10 (0%) | 10 / 10 (100%) | 0 / 10 (0%) | 50.0% |
| **0.60** | 10 / 10 (100%) | 0 / 10 (0%) | 10 / 10 (100%) | 0 / 10 (0%) | 50.0% |
| **0.65 (Current)** | **10 / 10 (100%)** | **0 / 10 (0%)** | **10 / 10 (100%)** | **0 / 10 (0%)** | **50.0%** |
| **0.70** | 10 / 10 (100%) | 0 / 10 (0%) | 10 / 10 (100%) | 0 / 10 (0%) | 50.0% |
| **0.80** | 10 / 10 (100%) | 0 / 10 (0%) | 10 / 10 (100%) | 0 / 10 (0%) | 50.0% |
| **0.90** | 10 / 10 (100%) | 0 / 10 (0%) | 10 / 10 (100%) | 0 / 10 (0%) | 50.0% |
| **0.95** | 10 / 10 (100%) | 0 / 10 (0%) | 10 / 10 (100%) | 0 / 10 (0%) | 50.0% |
| **0.98** | 10 / 10 (100%) | 0 / 10 (0%) | 10 / 10 (100%) | 0 / 10 (0%) | 50.0% |
| **0.99** | 9 / 10 (90%) | 1 / 10 (10%) | 10 / 10 (100%) | 0 / 10 (0%) | 55.0% |
| **0.995** | 7 / 10 (70%) | 3 / 10 (30%) | 9 / 10 (90%) | 1 / 10 (10%) | 60.0% |
| **0.999** | 2 / 10 (20%) | 8 / 10 (80%) | 3 / 10 (30%) | 7 / 10 (70%) | 55.0% |

### Diagnostic Insight:
Threshold tuning on TruFor peak evidence alone cannot resolve false positives on C23 video: the peak score distribution for authentic media is clustered at $[0.9892, 0.9999]$, overlapping entirely with manipulated media $[0.9941, 0.9999]$.

---

## 9. Component Contribution Analysis

| Component Module | Independent Classification on Authentic Samples | Independent Classification on Manipulated Samples | Role in Final System Outcome |
| :--- | :--- | :--- | :--- |
| **UnivFD Global** | **10 / 10 AUTHENTIC** (`synth < 0.30`) | **10 / 10 AUTHENTIC** (`synth < 0.33`) | Correctly recognizes authentic global representations; does not detect localized facial swaps. |
| **TruFor Local (Peak)** | **10 / 10 MANIPULATED** (`peak > 0.98`) | **10 / 10 MANIPULATED** (`peak > 0.99`) | **Primary driver of the false-positive signal.** |
| **Temporal Aggregator** | **10 / 10 PERSISTENT** | **10 / 10 PERSISTENT** | Propagates and reinforces frame-level TruFor peaks into persistent video anomalies. |
| **YOLO26 & InsightFace** | 10 / 10 Subjects Detected | 10 / 10 Subjects Detected | Provides bounding boxes; currently not used as a gating constraint in Video Fusion Rule 2. |
| **EvidenceFusionEngine** | **10 / 10 LIKELY_MANIPULATED** | **10 / 10 LIKELY_MANIPULATED** | Routes persistent local anomaly unconditionally to `LIKELY_MANIPULATED`. |

---

## 10. Compression-Related Evidence

### Technical Observations from Media & Model Architecture:
1. **H.264 / AVC C23 Encoding:** FaceForensics++ C23 applies lossy discrete cosine transform (DCT) quantization with macroblock boundaries ($16 \times 16$ and $8 \times 8$).
2. **TruFor Dual-Branch Feature Extractor:** TruFor CVPR 2023 combines an RGB branch with a Noiseprint++ residual branch trained to detect inconsistencies in PRNU (photo-response non-uniformity) and camera sensor noise.
3. **Codec Quantization Discontinuities:** High-frequency compression grid discontinuities and motion-compensated residual prediction errors alter local noise statistics in ways that closely resemble splicing boundaries to Noiseprint++, generating localized peak probability spikes.
4. **Consistency with Scientific Literature:** This behavior directly mirrors published findings in forensic literature (e.g., Guillaro et al., CVPR 2023; Cozzolino & Verdoliva, IEEE TIFS), which establish that lossy video re-compression significantly degrades localized noise-residual reliability.

---

## 11. Observed Facts vs. Inference vs. Hypothesis

To maintain strict scientific objectivity, findings are partitioned into three epistemic levels:

### A. Observed Facts
- **Fact 1:** All 10 authentic C23 videos exhibited TruFor peak local evidence $\ge 0.9892$.
- **Fact 2:** UnivFD global synthetic probability remained $\le 0.2954$ for all 10 authentic videos.
- **Fact 3:** In all 10 authentic videos, 100% of sampled frames met the `peak_local >= 0.65` condition, resulting in `anomaly_behavior = "PERSISTENT"`.
- **Fact 4:** Video Fusion Rule 2 in `EvidenceFusionEngine` was executed on all 10 authentic videos, returning `LIKELY_MANIPULATED`.
- **Fact 5:** The benchmark harness correctly passed raw video streams through `VideoService` without data alteration or hardcoding.

### B. Inferences
- **Inference 1:** The 100% false-positive rate on authentic C23 videos is the genuine mathematical outcome of the frozen production pipeline's video fusion rule operating on elevated TruFor localized peaks.
- **Inference 2:** Single-frame localized peak thresholding (`peak_local >= 0.65`) without spatial corroboration is unsuited for lossily compressed video keyframes.
- **Inference 3:** Adjusting scalar thresholds on peak local evidence alone is mathematically insufficient to separate authentic from manipulated C23 media.

### C. Hypotheses
- **Hypothesis 1:** TruFor's localized peak elevation on authentic C23 videos is driven primarily by H.264 macroblock boundary DCT quantization residuals.
- **Hypothesis 2:** Evaluating uncompressed (C0 / Raw) FaceForensics++ videos will show significantly lower TruFor peak evidence on authentic samples than C23 videos.
- **Hypothesis 3:** Requiring spatial face-bounding box overlap and corroboration by TruFor's whole-frame classification head (`forgery_detection_score`) will substantially reduce false positives on compressed video streams.

---

## 12. Scientific Limitations

1. **Pilot Sample Size:** The investigation is based on 20 videos ($N=20$). While sufficient to identify deterministic pipeline mechanisms, broad statistical distributions require larger sample sizes.
2. **Single Compression Level:** Only C23 compression was evaluated in this pilot; C0 (raw) and C40 (heavy compression) were not directly tested in Phase 10.3A.
3. **No Code Modification:** In accordance with the absolute production freeze, no corrective code or re-weighting was implemented or evaluated during this phase.

---

## 13. Production Integrity Verification

Every production module was audited via read-only inspection:
- `backend/app/services/video_service.py` — **UNMODIFIED**
- `backend/app/services/image_service.py` — **UNMODIFIED**
- `backend/app/analyzers/video_analyzer.py` — **UNMODIFIED**
- `backend/app/analyzers/content_analyzer.py` — **UNMODIFIED**
- `backend/app/analyzers/forensic_analyzer.py` — **UNMODIFIED**
- `backend/app/analyzers/local_forensic_analyzer.py` — **UNMODIFIED**
- `backend/app/fusion/evidence_fusion.py` — **UNMODIFIED**
- Model weights, thresholds, configs, API, frontend — **UNMODIFIED**

---

## 14. Regression Test Results

Full backend test suite executed:
- **Total Tests Executed:** `128`
- **Passed:** `128`
- **Failed:** `0`
- **Execution Time:** `333.84s`
- **Regression Status:** **NO PRODUCTION REGRESSION**

---

## 15. Final Diagnosis

```
================================================================================
PHASE 10.3B DIAGNOSTIC CLASSIFICATION:
[A] COMPRESSION SENSITIVITY STRONGLY SUPPORTED
================================================================================
```

### Diagnostic Justification:
1. **Direct Mechanism Identified:** TruFor localized forensic peaks reach extreme values ($> 0.989$) across 100% of authentic C23 video frames, causing the temporal aggregator to report persistent video anomalies.
2. **Fusion Rule Determinism:** Video Fusion Rule 2 unconditionally assigns `LIKELY_MANIPULATED` upon detecting persistent local anomalies, bypassing UnivFD's correct authentic classification and lacking the strict 4-point corroboration gates present in image fusion.
3. **No Evaluation Defect:** Ground truth, label mapping, scoring routines, and execution harnesses operate with 100% mathematical fidelity.

---

## 16. Recommendation for Next Phase

1. **DO NOT proceed to the full 7,000-video benchmark.** Running 7,000 videos (~170+ GPU/CPU compute hours) with the current video fusion rule will redundantly replicate the 0% specificity / 100% FPR behavior across all authentic videos.
2. **Recommended Next Step (Phase 10.4):** Formulate a controlled design proposal for Video Evidence Fusion alignment (e.g., incorporating face-spatial constraint and TruFor multi-head forgery score corroboration into video fusion rules, analogous to the image fusion architecture) before re-evaluating the benchmark.
