# PHASE 10.5 — CANDIDATE D VIDEO EVIDENCE FUSION VALIDATION REPORT

**Document Type:** Controlled Experimental Validation Report  
**Date:** 2026-09-13  
**Status:** Isolated Evaluation Artifact — Baseline Production Pipeline Remains 100% Frozen  
**Dataset Evaluated:** FaceForensics++ C23 ($N=20$, 10 AUTHENTIC, 10 MANIPULATED)  
**Experimental Artifacts Generated:**
- [`backend/evaluation/results/candidate_d_comparison_20260913_125713.csv`](file:///e:/Uni,DF/forensic-vision/backend/evaluation/results/candidate_d_comparison_20260913_125713.csv)
- [`backend/evaluation/results/candidate_d_summary_20260913_125713.json`](file:///e:/Uni,DF/forensic-vision/backend/evaluation/results/candidate_d_summary_20260913_125713.json)

---

## 1. Executive Summary & Objective

In Phase 10.5, the Phase 10.4 recommended architecture (**Candidate D — Unified Multi-Factor Video Evidence Fusion**) was implemented inside an isolated evaluation namespace ([`backend/evaluation/experimental/`](file:///e:/Uni,DF/forensic-vision/backend/evaluation/experimental/)) and experimentally evaluated against the frozen production baseline.

The primary objective was to empirically determine:
1. Whether Candidate D reduces the 100% false-positive rate observed on authentic H.264 C23 compressed videos in the frozen baseline.
2. What trade-offs Candidate D introduces regarding genuine manipulation recall.
3. How isolated sub-components (UnivFD alone, TruFor peak alone, TruFor forgery score alone, spatial overlap alone, temporal persistence alone, Candidates A–D) perform across a full 10-configuration ablation matrix.

---

## 2. Experimental Setup & Local Data Inspection

### Dataset & Compression Tiers:
- **Inspected Archive Path:** `D:\AutoCAD 2022\archive\`
- **Available Compression Tiers:** **`C23 ONLY`** (Neither uncompressed `C0` nor heavy-compressed `C40` partitions exist locally).
- **Evaluated Set:** 20 real FaceForensics++ C23 videos (10 Authentic YouTube originals, 10 Manipulated videos spanning Deepfakes, DFD, Face2Face, FaceShifter, FaceSwap, NeuralTextures).
- **Execution Mode:** Offline experimental synthesis operating directly on the verified Phase 10.3A raw multi-modal evidence logs with zero production modifications.

### Spatial Evidence Status:
- **Spatial Evidence Representation:** **`PARTIALLY AVAILABLE`**.
- **Details:** Subject and face counts (`subject_person_count`, `subject_face_count`) and maximum anomaly overlap percentages (`subject_max_anomaly_overlap_pct`) are extracted at representative keyframes by `VideoAnalyzer`. However, full timeline frame-by-frame polygon intersection maps are aggregated into a single scalar timeline maximum.

---

## 3. Candidate D Experimental Configuration

The candidate thresholds were defined in [`candidate_d_config.py`](file:///e:/Uni,DF/forensic-vision/backend/evaluation/experimental/candidate_d_config.py) strictly from the Phase 10.4 specification:

| Parameter Name | Value | Purpose |
| :--- | :---: | :--- |
| `GLOBAL_SYNTHETIC_HIGH` | `0.65` | UnivFD whole-image synthetic generation threshold |
| `GLOBAL_AUTHENTIC_LOW` | `0.35` | UnivFD authentic baseline threshold |
| `LOCAL_PEAK_HIGH_EVIDENCE` | `0.70` | TruFor localized peak anomaly high-evidence gate |
| `LOCAL_PEAK_MODERATE_EVIDENCE` | `0.65` | TruFor localized peak moderate gate |
| `FORGERY_SCORE_MODERATE` | `0.60` | TruFor whole-frame forgery score corroboration gate |
| `FORGERY_SCORE_LOW` | `0.45` | TruFor whole-frame authentic boundary |
| `SPATIAL_OVERLAP_STRONG` | `0.30` | 30% spatial overlap with detected subject/face |
| `SPATIAL_OVERLAP_MINIMAL` | `0.15` | 15% minimal spatial association |

---

## 4. Per-Sample Empirical Comparison (Baseline vs. Candidate D)

Extracted directly from [`candidate_d_comparison_20260913_125713.csv`](file:///e:/Uni,DF/forensic-vision/backend/evaluation/results/candidate_d_comparison_20260913_125713.csv):

| Sample ID | Ground Truth | Baseline Production Verdict | Candidate D Experimental Verdict | Candidate D Confidence | Candidate D Causal Decision Mechanism |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `FFPP_C23_ORIG_000` | **AUTHENTIC** | `LIKELY_MANIPULATED` | **`INDETERMINATE`** | `LOW` | Conflict: peak 1.00 uncorroborated by forgery 0.58 vs synth 28.1% |
| `FFPP_C23_ORIG_001` | **AUTHENTIC** | `LIKELY_MANIPULATED` | **`INDETERMINATE`** | `LOW` | Conflict: peak 1.00 uncorroborated by forgery 0.57 vs synth 26.6% |
| `FFPP_C23_ORIG_002` | **AUTHENTIC** | `LIKELY_MANIPULATED` | **`INDETERMINATE`** | `LOW` | Conflict: peak 1.00 uncorroborated by forgery 0.56 vs synth 25.6% |
| `FFPP_C23_ORIG_003` | **AUTHENTIC** | `LIKELY_MANIPULATED` | `LIKELY_MANIPULATED` | `HIGH` | Corroborated: peak 1.00, forgery 0.92, overlap 67.1% (Outlier FP) |
| `FFPP_C23_ORIG_004` | **AUTHENTIC** | `LIKELY_MANIPULATED` | **`INDETERMINATE`** | `LOW` | Conflict: peak 1.00 uncorroborated by forgery 0.39 vs synth 28.5% |
| `FFPP_C23_ORIG_005` | **AUTHENTIC** | `LIKELY_MANIPULATED` | `LIKELY_MANIPULATED` | `HIGH` | Corroborated: peak 1.00, forgery 0.62, overlap 57.6% (Outlier FP) |
| `FFPP_C23_ORIG_006` | **AUTHENTIC** | `LIKELY_MANIPULATED` | `LIKELY_MANIPULATED` | `HIGH` | Corroborated: peak 1.00, forgery 0.91, overlap 99.3% (Outlier FP) |
| `FFPP_C23_ORIG_007` | **AUTHENTIC** | `LIKELY_MANIPULATED` | **`INDETERMINATE`** | `LOW` | Conflict: peak 0.99 uncorroborated by forgery 0.33 vs synth 26.6% |
| `FFPP_C23_ORIG_008` | **AUTHENTIC** | `LIKELY_MANIPULATED` | **`INDETERMINATE`** | `LOW` | Conflict: peak 0.99 uncorroborated by forgery 0.19 vs synth 26.1% |
| `FFPP_C23_ORIG_009` | **AUTHENTIC** | `LIKELY_MANIPULATED` | **`INDETERMINATE`** | `LOW` | Conflict: peak 0.99 uncorroborated by forgery 0.38 vs synth 29.1% |
| `FFPP_C23_DEEPFAKES_000_003` | **MANIPULATED** | `LIKELY_MANIPULATED` | `LIKELY_MANIPULATED` | `HIGH` | Strong multi-head: peak 1.00, forgery 0.88, persistent |
| `FFPP_C23_DEEPFAKES_001_870` | **MANIPULATED** | `LIKELY_MANIPULATED` | **`INDETERMINATE`** | `LOW` | Conflict: peak 1.00 uncorroborated by forgery 0.55 (< 0.60 gate) |
| `FFPP_C23_DFD_01_02__meeting...` | **MANIPULATED** | `LIKELY_MANIPULATED` | **`INDETERMINATE`** | `LOW` | Conflict: peak 1.00 uncorroborated by forgery 0.28 (< 0.60 gate) |
| `FFPP_C23_DFD_01_02__outside...` | **MANIPULATED** | `LIKELY_MANIPULATED` | **`INDETERMINATE`** | `LOW` | Conflict: peak 1.00 uncorroborated by forgery 0.59 (< 0.60 gate) |
| `FFPP_C23_FACE2FACE_000_003` | **MANIPULATED** | `LIKELY_MANIPULATED` | `LIKELY_MANIPULATED` | `HIGH` | Strong multi-head: peak 1.00, forgery 0.75, persistent |
| `FFPP_C23_FACE2FACE_001_870` | **MANIPULATED** | `LIKELY_MANIPULATED` | `LIKELY_MANIPULATED` | `HIGH` | Strong multi-head: peak 1.00, forgery 0.76, persistent |
| `FFPP_C23_FACESHIFTER_000_003` | **MANIPULATED** | `LIKELY_MANIPULATED` | `LIKELY_MANIPULATED` | `HIGH` | Strong multi-head: peak 1.00, forgery 0.86, persistent |
| `FFPP_C23_FACESWAP_000_003` | **MANIPULATED** | `LIKELY_MANIPULATED` | **`INDETERMINATE`** | `LOW` | Conflict: peak 0.99 uncorroborated by forgery 0.59 (< 0.60 gate) |
| `FFPP_C23_FACESWAP_001_870` | **MANIPULATED** | `LIKELY_MANIPULATED` | **`INDETERMINATE`** | `LOW` | Spatial mismatch: peak 1.00, forgery 0.62, overlap 12.1% (< 30%) |
| `FFPP_C23_NEURALTEXTURES_000_003` | **MANIPULATED** | `LIKELY_MANIPULATED` | `LIKELY_MANIPULATED` | `HIGH` | Strong multi-head: peak 1.00, forgery 0.83, persistent |

---

## 5. False-Positive & Specificity Impact (Authentic C23 Media)

| Metric | Baseline Production Fusion | Candidate D Experimental Fusion | Empirical Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Authentic Samples Tested** | 10 | 10 | — |
| **Authentic False Positives (FP)** | **10 / 10** | **3 / 10** | **-70.0% (-7 False Positives)** |
| **Authentic False Positive Rate (FPR)** | **100.0%** | **30.0%** | **-70.0%** |
| **Authentic Indeterminate Allocations** | 0 / 10 | 7 / 10 | +70.0% |
| **Authentic Definite True Negatives** | 0 / 10 | 0 / 10 | 0.0% |

### Key Forensic Observation:
By enforcing conflict resolution between uncorroborated localized peaks and authentic whole-image baselines, **Candidate D eliminated 7 out of 10 authentic false positives**, converting ambiguous compressed videos into `INDETERMINATE` rather than falsely declaring them to be deepfakes.

---

## 6. Manipulated Media Sensitivity & Recall Impact

| Metric | Baseline Production Fusion | Candidate D Experimental Fusion | Empirical Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Manipulated Samples Tested** | 10 | 10 | — |
| **Definite True Positives (TP)** | **10 / 10** | **5 / 10** | -50.0% |
| **False Negatives (FN - Mistaken for Real)** | **0 / 10** | **0 / 10** | **0.0% (Zero False Negatives)** |
| **Manipulated Indeterminate Allocations** | 0 / 10 | 5 / 10 | +50.0% |
| **Definite Manipulation Recall** | **100.0%** | **50.0%** | -50.0% |

### Key Forensic Observation:
The 5 manipulated samples routed to `INDETERMINATE` (`Deepfakes_001_870`, `DFD_meeting`, `DFD_outside`, `FaceSwap_000_003`, `FaceSwap_001_870`) had TruFor whole-frame forgery scores between `0.28` and `0.59` (just below the $0.60$ gate) or face bounding overlap of $12.1\%$ on wide-angle shots. Importantly, **zero manipulated samples were falsely classified as authentic (`FN = 0`)**.

---

## 7. Multi-Class Confusion Matrix Comparison

### Baseline Production Fusion Matrix ($N=20$):
| Ground Truth \ Predicted | AUTHENTIC | MANIPULATED | AI_GENERATED | INDETERMINATE | UNSCANNABLE | Total Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AUTHENTIC** | 0 | **10** (FP) | 0 | 0 | 0 | **10** |
| **MANIPULATED** | 0 | **10** (TP) | 0 | 0 | 0 | **10** |

### Candidate D Experimental Fusion Matrix ($N=20$):
| Ground Truth \ Predicted | AUTHENTIC | MANIPULATED | AI_GENERATED | INDETERMINATE | UNSCANNABLE | Total Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AUTHENTIC** | 0 | **3** (FP) | 0 | **7** | 0 | **10** |
| **MANIPULATED** | 0 | **5** (TP) | 0 | **5** | 0 | **10** |

---

## 8. Full 10-Configuration Ablation Matrix

All 10 experimental configurations evaluated on the identical pilot raw records:

| Config Code | Configuration Description | TP | FP | TN | FN | Indet | Accuracy | Precision | Recall | Specificity | F1-Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | UnivFD Global Alone | 0 | 0 | 10 | 10 | 0 | 50.0% | 0.0% | 0.0% | 100.0% | 0.0% |
| **B** | TruFor Peak Alone ($\ge 0.65$) | 10 | 10 | 0 | 0 | 0 | 50.0% | 50.0% | 100.0% | 0.0% | 66.7% |
| **C** | TruFor Forgery Score Alone ($\ge 0.60$) | 7 | 4 | 6 | 3 | 0 | 65.0% | 63.6% | 70.0% | 60.0% | 66.7% |
| **D** | Spatial Overlap Alone ($\ge 30\%$) | 3 | 5 | 5 | 7 | 0 | 40.0% | 37.5% | 30.0% | 50.0% | 33.3% |
| **E** | Temporal Persistence Alone | 10 | 10 | 0 | 0 | 0 | 50.0% | 50.0% | 100.0% | 0.0% | 66.7% |
| **F** | **Baseline Production Fusion (Control)** | **10** | **10** | **0** | **0** | **0** | **50.0%** | **50.0%** | **100.0%** | **0.0%** | **66.7%** |
| **G** | Candidate A (Spatial Corroboration) | 3 | 5 | 0 | 0 | 12 | 15.0% | 37.5% | 30.0% | 0.0% | 33.3% |
| **H** | Candidate B (Multi-Head TruFor) | 7 | 4 | 0 | 0 | 9 | 35.0% | 63.6% | 70.0% | 0.0% | 66.7% |
| **I** | Candidate C (Temporal Modulation) | 6 | 3 | 0 | 0 | 11 | 30.0% | 66.7% | 60.0% | 0.0% | 63.2% |
| **J** | **Candidate D (Unified Multi-Factor)** | **5** | **3** | **0** | **0** | **12** | **25.0%** | **62.5%** | **50.0%** | **0.0%** | **55.6%** |

---

## 9. Statistical & Experimental Limitations

1. **Sample Size ($N=20$):** Findings characterize deterministic rule behavior on the pilot partition but do not constitute a full dataset benchmark.
2. **Compression Partition Availability:** Only H.264 C23 media was locally available. C0 and C40 performance remain unmeasured.
3. **Spatial Overlap Metric Representation:** Spatial overlap is currently recorded as a single timeline maximum rather than per-frame bounding intersection trajectories.

---

## 10. Success Criteria Classification

```
================================================================================
PHASE 10.5 EXPERIMENTAL CLASSIFICATION:
[PARTIAL]
================================================================================
```

### Classification Rationale:
- **Strengths:** Candidate D successfully eliminates **70% of authentic false alarms** (reducing FP from 10 to 3) by enforcing conflict resolution to `INDETERMINATE`, with **zero false negatives**.
- **Trade-offs:** 5 manipulated samples were routed to `INDETERMINATE` due to tight whole-frame forgery thresholds ($< 0.60$) on localized crops, indicating that threshold calibration on an independent tuning set is necessary before production adoption.

---

## 11. Final Integrity & Test Suite Audit

- **Production Integrity:** All production files (`video_service.py`, `image_service.py`, `video_analyzer.py`, `content_analyzer.py`, `forensic_analyzer.py`, `local_forensic_analyzer.py`, `evidence_fusion.py`, `config.py`, model weights) remain **100% byte-for-byte untouched**.
- **Phase 10.5 Unit Tests:** **`6 passed, 0 failed`** ([`backend/tests/test_phase10_5_candidate_d.py`](file:///e:/Uni,DF/forensic-vision/backend/tests/test_phase10_5_candidate_d.py)).
- **Full Backend Regression Suite:** **`134 passed, 0 failed`** (128 core + 6 Phase 10.5).
