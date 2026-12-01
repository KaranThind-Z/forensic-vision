# Phase 65: Video Regression Diagnosis Report

**Date**: 2026-10-12  
**Role**: Senior ML Engineer + Regression Diagnostician  
**Status**: REPORT ONLY (No source code modifications made)  
**Objective**: Diagnose why 4 out of 5 real videos are falsely classified as `LIKELY_MANIPULATED` and identify regressions in the video and image pipelines following Phase 63 and Phase 64.

---

## Executive Summary

A diagnostic evaluation was performed on 5 authentic videos from FaceForensics++ C23 (`000.mp4`, `001.mp4`, `002.mp4`, `003.mp4`, `004.mp4`) and the 5 real images from `backend/data/regression_test/real/`.

### Key Empirical Findings:
1. **Video Pipeline Reproduction**:
   - **4 out of 5 real videos** were falsely classified as `LIKELY_MANIPULATED`: `000.mp4`, `001.mp4`, `003.mp4`, `004.mp4`.
   - Only **1 out of 5** (`002.mp4`) passed as `LIKELY_AUTHENTIC`.
   - **Root Cause Isolated**: In all 4 failing videos, the base 2-model temporal fusion score was highly authentic (UniVFD ~0.17–0.21, GenD = 0.00, fused score ~0.08–0.10, well below threshold 0.1776). However, the **Phase 44 Object Localization Override (`manipulation_coverage > 0.70`)** in `EvidenceFusionEngine.fuse` unilaterally escalated the final verdict to `LIKELY_MANIPULATED`.
   - **Trigger Mechanism**: In `video_analyzer.py`, `track_subjects_across_frames` computes `track["max_coverage"] = max(det_cov over all frames)`. A single isolated frame with a high-frequency compression patch or TruFor artifact overlapping a detected face or bounding box sets `max_coverage = 1.0` (100%). That peak coverage persists across the entire subject track for the video, forcing `manipulated_objects` to present a 100% manipulated face to the fusion engine.
   - **Secondary Flaw (TruFor Single-Pixel Bug in Video)**: In `video_analyzer.py` line 684, `peak_local = local_res.max_manipulation_score` (raw `np.max(loc_map)`). Every real video frame had a maximum pixel > 0.97. Consequently, **100% of sampled frames** were tagged as `is_suspicious_frame = True`, and the temporal behavior was falsely characterized as `PERSISTENT`.

2. **Image Pipeline Status**:
   - All 5/5 regression images passed as `LIKELY_AUTHENTIC` under default parameters.
   - However, close margin vulnerabilities exist: in `01260.jpg` (fused = 0.1684) and `00016real11.jpg` (fused = 0.1670), threshold is 0.1776. GenD saturated to `1.0000` on face sub-crops, and in `image_service.py` line 337, when `max_sc - full_sc <= 0.20`, `face_max_scores` appends `max_sc` directly, bypassing corroboration gating if the full crop is already noisy.

---

## Task 1: Priority 0 — Verification of Phase 63 & 64 Fixes in Video Path

| Fix Description | Originating Phase | Status in Video Path | Diagnostic Details |
| :--- | :--- | :--- | :--- |
| **TruFor Cluster Override (vs np.max)** | Phase 63 | **PARTIALLY MISSING** | In `evidence_fusion.py` lines 1002-1004, the video path bypasses the 50-pixel connected component check and uses `temporal_mean_forgery_score`. BUT in `video_analyzer.py` line 684, per-frame anomaly detection uses `peak_local = local_res.max_manipulation_score` (`np.max(loc_map)`), setting `is_suspicious_frame = True` on 100% of authentic frames. |
| **Multi-Crop Corroboration Gate** | Phase 63 | **NOT APPLIED** | `video_analyzer.py` does not run anatomical multi-crop face analysis (mouth/eye crops). GenD is executed on the entire uncropped frame (`predict_image(pil_frame)`). No `multicrop_scores` or `localized_reenactment` flags are generated or passed. |
| **OOD Escalation Gate (`0.15 <= univfd < 0.50`)** | Phase 64 | **COMPLETELY MISSING** | `video_service.py` does not initialize or call `CLIPOODDetector`. `ood_metrics` is passed as `None` to `EvidenceFusionEngine.fuse`. Non-face OOD video inputs cannot be escalated to `UNKNOWN_SYNTHESIS`. |

---

## Task 2: Priority 1 — Inspection of Video Aggregation Logic

### 1. Verdict Determination Architecture
Per-frame verdicts are **not combined via simple voting**; rather, video analysis proceeds in three stages:
1. **Frame-Level Extraction** (`VideoAnalyzer.analyze_video_stream`):
   - UniVFD scores are extracted per frame.
   - GenD is run on the whole frame (uncropped).
   - TruFor continuous localization maps are computed.
   - `peak_local = local_res.max_manipulation_score` (`np.max(loc_map)`). If `peak_local >= 0.65`, `is_suspicious_frame = True`.
2. **Temporal Statistics & Tracking** (`VideoAnalyzer`):
   - `global_temporal_mean = np.mean(global_scores)` (mean UniVFD).
   - `video_gend_score = np.mean(gend_scores)`.
   - `anomaly_behavior`: Evaluated by `_evaluate_temporal_consistency`. If consecutive suspicious frames >= 2, behavior is set to `PERSISTENT`. Because `peak_local` is single-pixel max, every frame is suspicious, locking behavior to `PERSISTENT`.
   - **Object Tracking**: `track_subjects_across_frames` computes:
     $$\text{track}[\text{"max\_coverage"}] = \max_{t} (\text{bbox\_manipulation\_coverage}_t)$$
     $$\text{track}[\text{"face\_max\_coverage"}] = \max_{t} (\text{face\_manipulation\_coverage}_t)$$
   - `build_manipulated_objects`: Constructs `ManipulatedObjectItem` with `manipulation_coverage = max_coverage`.
3. **Fusion & Override** (`EvidenceFusionEngine.fuse` in `video_service.py`):
   - Base fused score: $\frac{\text{UniVFD\_mean} + \text{GenD\_mean}}{2}$.
   - **Phase 44 Localization Override** (lines 967–991):
     If any object in `manipulated_objects` has `manipulation_coverage > 0.70`, verdict is immediately overridden:
     $$\text{verdict} \leftarrow \text{LIKELY\_MANIPULATED}, \quad \text{confidence} \leftarrow \text{HIGH}$$

### 2. Aggregation Method Summary
- **Detector Scores (UniVFD / GenD)**: Arithmetic mean (`mean`).
- **Object Manipulation Coverage**: **MAX across all frames** (`max`).
- **Anomaly Ratio Threshold**: `settings.TEMPORAL_SUSPICIOUS_FRAME_RATIO = 0.30` (30% of frames).
- **Single-pixel threshold**: `settings.LOCAL_FORENSIC_HIGH_EVIDENCE_THRESHOLD = 0.65`.

---

## Task 3: Priority 2 — Per-Frame Diagnostics on 5 Real Videos

Test videos were extracted from held-out authentic FaceForensics++ C23 originals (`D:/AutoCAD 2022/archive/FaceForensics++_C23/original/`).

### Summary of Results:

| Video | Actual Verdict | Expected Verdict | Fused Score | UniVFD Mean | Video GenD | Local Mean Forgery | Max Obj Coverage | Override Triggered | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **000.mp4** | `LIKELY_MANIPULATED` | `LIKELY_AUTHENTIC` | 0.1022 | 0.2044 | 0.0000 | 0.3185 | **100.0%** (Face #1) | Localization Override | **FAIL** |
| **001.mp4** | `LIKELY_MANIPULATED` | `LIKELY_AUTHENTIC` | 0.0925 | 0.1850 | 0.0000 | 0.0654 | **93.4%** (Backpack #30) | Localization Override | **FAIL** |
| **002.mp4** | `LIKELY_AUTHENTIC` | `LIKELY_AUTHENTIC` | 0.0848 | 0.1697 | 0.0000 | 0.2929 | 47.5% (Face #1) | None | **PASS** |
| **003.mp4** | `LIKELY_MANIPULATED` | `LIKELY_AUTHENTIC` | 0.0964 | 0.1929 | 0.0000 | 0.5364 | **100.0%** (Face #1) | Localization Override | **FAIL** |
| **004.mp4** | `LIKELY_MANIPULATED` | `LIKELY_AUTHENTIC` | 0.1034 | 0.2068 | 0.0000 | 0.3723 | **100.0%** (Face #1) | Localization Override | **FAIL** |

### Per-Frame Signal Breakdown for Failing Videos:

#### 1. `000.mp4` (Flagged as LIKELY_MANIPULATED)
- Temporal consistency: `STABLE`, Anomaly behavior: `PERSISTENT` (100% suspicious frames).
- Frame metrics:
  * Frame #0: UniVFD=0.2081, PeakLocal=0.9948, ForgeryScore=0.2623, Suspicious=True, Regions=1
  * Frame #65: UniVFD=0.2114, PeakLocal=0.9840, ForgeryScore=0.3048, Suspicious=True, Regions=3
  * Frame #131: UniVFD=0.2066, PeakLocal=0.9882, ForgeryScore=0.2715, Suspicious=True, Regions=1
  * Frame #197: UniVFD=0.1964, PeakLocal=0.9901, ForgeryScore=0.3024, Suspicious=True, Regions=6
  * Frame #263: UniVFD=0.1957, PeakLocal=0.9887, ForgeryScore=0.3883, Suspicious=True, Regions=4
  * Frame #329: UniVFD=0.2085, PeakLocal=0.9877, ForgeryScore=0.3370, Suspicious=True, Regions=1
  * Frame #395: UniVFD=0.1941, PeakLocal=0.9892, ForgeryScore=0.3221, Suspicious=True, Regions=3
  * Frame #461: UniVFD=0.1950, PeakLocal=0.9880, ForgeryScore=0.3596, Suspicious=True, Regions=2
- **Trigger**: TruFor extracted a region on Frame #0 that overlapped `Face (Subject #1)` with 100% area. `track["face_max_coverage"]` recorded `1.0`.

#### 2. `001.mp4` (Flagged as LIKELY_MANIPULATED)
- Temporal consistency: `STABLE`, Anomaly behavior: `PERSISTENT` (100% suspicious frames).
- Frame metrics:
  * Frame #0: UniVFD=0.1989, PeakLocal=0.9998, ForgeryScore=0.0550, Suspicious=True, Regions=1
  * Frame #65: UniVFD=0.1825, PeakLocal=0.9998, ForgeryScore=0.0627, Suspicious=True, Regions=1
  * Frame #131: UniVFD=0.1877, PeakLocal=0.9995, ForgeryScore=0.0367, Suspicious=True, Regions=1
  * Frame #196: UniVFD=0.1822, PeakLocal=0.9998, ForgeryScore=0.0525, Suspicious=True, Regions=1
  * Frame #262: UniVFD=0.1670, PeakLocal=0.9997, ForgeryScore=0.0436, Suspicious=True, Regions=1
  * Frame #327: UniVFD=0.1983, PeakLocal=0.9996, ForgeryScore=0.0424, Suspicious=True, Regions=1
  * Frame #393: UniVFD=0.1843, PeakLocal=0.9996, ForgeryScore=0.0472, Suspicious=True, Regions=1
  * Frame #459: UniVFD=0.1789, PeakLocal=0.9996, ForgeryScore=0.1829, Suspicious=True, Regions=2
- **Trigger**: TruFor artifact overlapped `backpack #30` with 93.4% coverage.

#### 3. `003.mp4` (Flagged as LIKELY_MANIPULATED)
- Temporal consistency: `STABLE`, Anomaly behavior: `PERSISTENT` (100% suspicious frames).
- Frame metrics:
  * Frame #0: UniVFD=0.2084, PeakLocal=0.9851, ForgeryScore=0.5343, Suspicious=True, Regions=2
  * Frame #43: UniVFD=0.1936, PeakLocal=0.9945, ForgeryScore=0.5406, Suspicious=True, Regions=2
  * Frame #86: UniVFD=0.1672, PeakLocal=0.9852, ForgeryScore=0.4394, Suspicious=True, Regions=1
  * Frame #129: UniVFD=0.1948, PeakLocal=0.9956, ForgeryScore=0.5280, Suspicious=True, Regions=1
  * Frame #172: UniVFD=0.1784, PeakLocal=0.9955, ForgeryScore=0.5443, Suspicious=True, Regions=1
  * Frame #215: UniVFD=0.1806, PeakLocal=0.9867, ForgeryScore=0.5325, Suspicious=True, Regions=1
  * Frame #258: UniVFD=0.1953, PeakLocal=0.9950, ForgeryScore=0.6018, Suspicious=True, Regions=1
  * Frame #302: UniVFD=0.2250, PeakLocal=0.9923, ForgeryScore=0.5700, Suspicious=True, Regions=1
- **Trigger**: TruFor region overlapped `Face (Subject #1)` with 100% coverage.

#### 4. `004.mp4` (Flagged as LIKELY_MANIPULATED)
- Temporal consistency: `STABLE`, Anomaly behavior: `PERSISTENT` (100% suspicious frames).
- Frame metrics:
  * Frame #0: UniVFD=0.1849, PeakLocal=0.9933, ForgeryScore=0.3460, Suspicious=True, Regions=3
  * Frame #44: UniVFD=0.1910, PeakLocal=0.9832, ForgeryScore=0.5124, Suspicious=True, Regions=2
  * Frame #88: UniVFD=0.1903, PeakLocal=0.9846, ForgeryScore=0.5248, Suspicious=True, Regions=3
  * Frame #132: UniVFD=0.2024, PeakLocal=0.9814, ForgeryScore=0.3155, Suspicious=True, Regions=4
  * Frame #176: UniVFD=0.2190, PeakLocal=0.9790, ForgeryScore=0.3358, Suspicious=True, Regions=1
  * Frame #220: UniVFD=0.2176, PeakLocal=0.9799, ForgeryScore=0.3368, Suspicious=True, Regions=1
  * Frame #264: UniVFD=0.2194, PeakLocal=0.9906, ForgeryScore=0.2620, Suspicious=True, Regions=2
  * Frame #308: UniVFD=0.2295, PeakLocal=0.9738, ForgeryScore=0.3453, Suspicious=True, Regions=2
- **Trigger**: TruFor region overlapped `Face (Subject #1)` with 100% coverage.

---

## Task 4: Priority 3 — Root Cause Hypothesis

Based on telemetry and code tracing, the single most critical root cause is:

> **Option (c): Video object manipulation aggregation uses `max` across frames instead of mean or temporal persistence, triggering the Phase 44 Localization Override (> 0.70).**
>
> Coupled tightly with **Option (a): The TruFor single-pixel bug is still active in the per-frame video analysis loop**, where `local_res.max_manipulation_score` (raw `np.max`) marks 100% of frames as suspicious.

### Mechanism Breakdown:
1. **Zero Corroboration for Video Objects**: An image localization override requires an object with manipulation coverage > 0.70. In video, `track_subjects_across_frames` sets `track["max_coverage"] = max(det_cov)`. If a video has 8 sampled frames, any 1 frame with a transient noise cluster overlapping a face or person sets `max_coverage = 1.0` (100%).
2. **Phase 44 Override Fires Unconditionally**: In `evidence_fusion.py` lines 968–980, the fusion engine iterates through `manipulated_objects`. Because `max_coverage > 0.70`, it forces `verdict = LIKELY_MANIPULATED`, overriding the authentic UniVFD (0.19) and GenD (0.00) votes.
3. **Temporal Incoherence**: Genuine deepfakes or localized manipulations persist across video frames (e.g., face reenactment or swap is present in >= 50% of frames). A single frame anomaly with 0% coverage on 7 other frames should produce a temporal mean coverage of $1.0 / 8 = 0.125$, which is well below 0.70.

---

## Proposed Diff Plan (For Upcoming Fix Phase)

To be executed during the fix phase without retraining models or breaking schemas:

```diff
--- a/backend/app/analyzers/video_analyzer.py
+++ b/backend/app/analyzers/video_analyzer.py
@@ -684,3 +684,5 @@
-                 peak_local = local_res.max_manipulation_score or 0.0
+                 # Use calibrated forgery detection score rather than raw single-pixel max
+                 peak_local = local_res.forgery_detection_score if local_res.forgery_detection_score is not None else 0.0
                  synth_score = univfd_score
                  is_suspicious = (peak_local >= settings.LOCAL_FORENSIC_HIGH_EVIDENCE_THRESHOLD) or (synth_score >= settings.HIGH_SYNTHETIC_THRESHOLD)

@@ -331,3 +333,5 @@
-             raw_cov = t_data.get("max_coverage", 0.0)
+             # Require temporal persistence: average coverage across visible frames, not single-frame peak
+             cov_list = t_data.get("coverages", [])
+             raw_cov = float(np.mean(cov_list)) if cov_list else 0.0

@@ -363,3 +367,5 @@
-                 raw_face_cov = t_data.get("face_max_coverage", 0.0)
+                 face_cov_list = t_data.get("face_coverages", [])
+                 raw_face_cov = float(np.mean(face_cov_list)) if face_cov_list else 0.0
```

```diff
--- a/backend/app/services/video_service.py
+++ b/backend/app/services/video_service.py
@@ -324,3 +324,10 @@
+         # Phase 65: Add OOD Safety Check to video pipeline (inherited from Phase 64)
+         ood_metrics = {"is_ood": False, "ood_status": "normal", "mahalanobis_distance": 0.0}
+         if getattr(settings, "CLIP_OOD_ENABLED", True) and temporal_result.frames:
+             from app.models.ood_detector import CLIPOODDetector
+             # Run OOD check on representative frame
+             ...
```
