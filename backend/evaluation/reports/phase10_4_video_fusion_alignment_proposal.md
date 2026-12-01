# PHASE 10.4 — VIDEO EVIDENCE FUSION ARCHITECTURE ALIGNMENT PROPOSAL

**Document Status:** Formal Architecture Specification (Read-Only Proposal)  
**Author:** AI Pair Programmer & Forensic Architecture Team  
**Date:** 2026-09-13  
**Implementation Constraint:** Zero Code Changes — Absolute Production Freeze Maintained  
**Target Next Phase for Implementation:** Phase 10.5 (Subject to Formal Review & Approval)

---

## 1. Executive Summary

During the Phase 10.3A benchmark pilot and Phase 10.3B root-cause diagnostic investigation, a systematic vulnerability was empirically verified in the video forensic inference pipeline:
- On 10 real authentic FaceForensics++ C23 videos, the production pipeline produced a **100% false-positive rate** (10/10 classified as `LIKELY_MANIPULATED`), resulting in 0% specificity and 50% overall binary accuracy on the 20-video pilot.
- Investigation established that while the Universal Fake Detector (UnivFD + CLIP ViT-L/14) correctly classified 10/10 authentic videos as authentic (`synthetic_probability < 0.30`), TruFor's localized noise-residual branch (Noiseprint++) produced peak local evidence values $\ge 0.9892$ across 100% of sampled frames on all 10 authentic videos.
- The root cause was traced to a structural asymmetry between the **Image Fusion** and **Video Fusion** decision paths in [`EvidenceFusionEngine`](file:///e:/Uni,DF/forensic-vision/backend/app/fusion/evidence_fusion.py):
  - **Image Fusion** enforces a strict 4-point corroboration gate (requiring TruFor peak $\ge 0.70$, TruFor whole-image forgery score $\ge 0.70$, reliability tier == `HIGH`, and $\ge 30\%$ spatial overlap with a detected face/subject) before declaring localized manipulation against an authentic global baseline.
  - **Video Fusion Rule 2** unconditionally assigns `LIKELY_MANIPULATED` whenever `peak_local >= 0.65` and `persistent_anomaly == True`, completely bypassing whole-frame forgery corroboration and face/subject spatial overlap constraints.
- This document presents a formal architectural specification to align Video Evidence Fusion with Image Fusion principles, proposing four candidate designs, detailing controlled experiment designs across compression tiers (C0, C23, C40), and specifying rigorous scientific safeguards to ensure no premature production changes occur.

---

## 2. Current Frozen Architecture

The production forensic system follows a strictly modular, sequential pipeline:

```
Input Media (Image / Video Stream)
    ↓
Validation & Quality Gate (ValidationService / OpenCV Inspection)
    ↓
Content & Demographic Analysis (ContentAnalyzer: YOLO26 + InsightFace)
    ↓
Global Synthetic Authenticity Detection (ForensicAnalyzer: UnivFD + CLIP ViT-L/14 + fc)
    ↓
Local Forensic Manipulation Localization (LocalForensicAnalyzer: TruFor Dual-Branch RGB + Noiseprint++)
    ↓
Video Temporal Consistency & Track Aggregator (VideoAnalyzer: TemporalForensicsService)
    ↓
Evidence Fusion & Final Verdict Synthesis (EvidenceFusionEngine)
    ↓
Structured Forensic Response (AnalysisResponse / FinalAssessmentReport)
```

### Module Responsibilities:
1. **YOLO26 & InsightFace:** Extract subject bounding boxes, face locations, and demographic appearance attributes without computing authenticity scores.
2. **UnivFD:** Computes a continuous global synthetic probability score ($p \in [0, 1]$) representing whole-frame AI generation likelihood.
3. **TruFor:** Generates two distinct outputs:
   - A 2D localized pixel-level manipulation map with a continuous peak anomaly score (`max_manipulation_score` / `peak_local_evidence`).
   - A whole-image classification score (`forgery_detection_score` / `integrity_score`).
4. **Temporal Forensics:** Tracks subjects across sampled keyframes (1.0 FPS, max 20 frames), evaluates inter-frame feature continuity, and assigns temporal consistency (`STABLE`, `MODERATE_DRIFT`, `ERRATIC`) and anomaly behavior (`PERSISTENT`, `INTERMITTENT`, `TRANSIENT`).
5. **Evidence Fusion Engine:** Evaluates categorical evidence summaries, computes multi-module agreement state, and synthesizes the final verdict using explainable decision factors without score averaging.

---

## 3. Current Image Fusion Logic

In [`backend/app/fusion/evidence_fusion.py:419-487`](file:///e:/Uni,DF/forensic-vision/backend/app/fusion/evidence_fusion.py#L419-L487), image decision synthesis is governed by seven discrete cases (Cases A through G) and a strict 4-point corroboration rule:

```python
# Image Corroborated Local Manipulation Rule:
has_subject_overlap_30 = (
    associations is not None and
    any(a.overlap_percentage >= 30.0 for a in associations)
)
is_corroborated_manipulation = (
    local_ev.available and
    (local_ev.peak_local_evidence is not None and local_ev.peak_local_evidence >= 0.70) and
    (local_ev.forgery_detection_score is not None and local_ev.forgery_detection_score >= 0.70) and
    local_ev.reliability == "HIGH" and
    has_subject_overlap_30
)

if is_corroborated_manipulation:
    return AuthenticityClassification.LIKELY_MANIPULATED, factors, ...

# Conflict Handling:
# CASE C: Global AUTHENTIC + Local STRONG (without corroboration) -> INDETERMINATE
if g_auth and l_strong:
    return AuthenticityClassification.INDETERMINATE, factors, "Localized forensic anomalies were detected, but global synthetic evidence is not sufficiently supportive; conflicting signals."

# CASE E: Global AUTHENTIC + Local WEAK -> LIKELY_AUTHENTIC
if g_auth and l_weak:
    return AuthenticityClassification.LIKELY_AUTHENTIC, factors, ...

# CASE G: Global AUTHENTIC + Local NONE -> LIKELY_AUTHENTIC
if g_auth and l_none:
    return AuthenticityClassification.LIKELY_AUTHENTIC, factors, ...
```

### Key Properties of Image Fusion:
- **Zero False-Positive Leakage on Conflict:** If TruFor produces an isolated local peak but global synthetic evidence is authentic ($p \le 0.35$), Image Fusion classifies the result conservatively as `INDETERMINATE` (Case C) rather than declaring a fake.
- **Corroboration Requirement:** A localized manipulation verdict against an authentic global background requires **all four** conditions simultaneously: peak $\ge 0.70$, whole-frame forgery score $\ge 0.70$, `HIGH` reliability tier, and spatial face/subject overlap $\ge 30\%$.

---

## 4. Current Video Fusion Logic

In [`backend/app/fusion/evidence_fusion.py:371-416`](file:///e:/Uni,DF/forensic-vision/backend/app/fusion/evidence_fusion.py#L371-L416), video decision synthesis is executed through a dedicated video branch:

```python
# VIDEO EVALUATION PATH
if media_type == MediaType.VIDEO and temporal_ev is not None and temporal_ev.available:
    ...
    g_mean = temporal_ev.global_temporal_mean if temporal_ev.global_temporal_mean is not None else (global_ev.synthetic_score or 0.0)
    l_peak = temporal_ev.local_temporal_median if temporal_ev.local_temporal_median is not None else (local_ev.peak_local_evidence or 0.0)

    # 1. Whole-frame synthetic generation priority
    if g_mean >= settings.FORENSIC_GLOBAL_SYNTHETIC_THRESHOLD and (temporal_ev.persistent_anomaly or (temporal_ev.suspicious_frame_percentage or 0) >= 30.0 or l_peak >= 0.65):
        return AuthenticityClassification.LIKELY_AI_GENERATED, factors, ...

    # 2. Localized Manipulation Priority
    if l_peak >= settings.LOCAL_FORENSIC_HIGH_EVIDENCE_THRESHOLD and (temporal_ev.persistent_anomaly or (temporal_ev.suspicious_frame_percentage or 0) >= (settings.TEMPORAL_SUSPICIOUS_FRAME_RATIO * 100.0)):
        return AuthenticityClassification.LIKELY_MANIPULATED, factors, f"Persistent localized pixel manipulation anomalies detected across video timeline..."

    # 3. Single isolated transient anomaly -> INDETERMINATE
    if temporal_ev.transient_anomaly:
        return AuthenticityClassification.INDETERMINATE, factors, ...

    # 4. Moderate/Weak localized anomalies without sufficient corroboration -> INDETERMINATE
    if l_peak >= settings.LOCAL_ANOMALY_WEAK_THRESHOLD and not temporal_ev.persistent_anomaly:
        return AuthenticityClassification.INDETERMINATE, factors, ...

    # 5. Authentic Baseline
    if g_mean <= settings.FORENSIC_GLOBAL_AUTHENTIC_THRESHOLD and l_peak < settings.LOCAL_ANOMALY_WEAK_THRESHOLD and not temporal_ev.persistent_anomaly:
        return AuthenticityClassification.LIKELY_AUTHENTIC, factors, ...

    return AuthenticityClassification.INDETERMINATE, factors, ...
```

---

## 5. Phase 10.3A/10.3B Empirical Findings

### 20-Sample Pilot Summary ($N=20$):
- **Authentic Videos ($N=10$):** 10 / 10 classified as `LIKELY_MANIPULATED` (0% Specificity, 100% FPR).
- **Manipulated Videos ($N=10$):** 10 / 10 classified as `LIKELY_MANIPULATED` (100% Recall, 0% FNR).
- **Overall Accuracy:** $50.00\%$ ($TP=10, FP=10, TN=0, FN=0$).

### Key Empirical Signal Measurements:
1. **UnivFD Synthetic Probability:**
   - Authentic C23 videos: Range $[0.2177, 0.2954]$, Mean: `0.2690` (Correctly Authentic).
   - Manipulated C23 videos: Range $[0.2669, 0.3250]$, Mean: `0.2877`.
2. **TruFor Peak Local Manipulation Evidence:**
   - Authentic C23 videos: Range $[0.9892, 0.9999]$, Mean: `0.9959`.
   - Manipulated C23 videos: Range $[0.9941, 0.9999]$, Mean: `0.9984`.
3. **TruFor Whole-Frame Forgery Score:**
   - Authentic C23 videos: Range $[0.1862, 0.9228]$, Mean: `0.5455`, Median: `0.5625`.
   - Manipulated C23 videos: Range $[0.2801, 0.8769]$, Mean: `0.6708`, Median: `0.6847`.
4. **Suspicious Frame Percentage:**
   - Authentic C23 videos: $100.0\%$ (171 / 171 frames across all 10 videos).
   - Manipulated C23 videos: $100.0\%$ (178 / 178 frames across all 10 videos).

---

## 6. Root-Cause Chain

The false-positive vulnerability on authentic compressed videos arises from a 4-stage deterministic amplification chain:

```
[Stage 1: Codec Quantization Noise]
Lossy H.264 C23 compression creates DCT block edge discontinuities and high-frequency quantization residuals.
    ↓
[Stage 2: TruFor Localized Response]
TruFor's Noiseprint++ residual branch registers these compression discontinuities as high-probability local tampering (peak score ≥ 0.9892 on every keyframe).
    ↓
[Stage 3: Frame-Level Heuristic Coupling]
VideoAnalyzer:479 marks any frame with peak_local ≥ 0.65 as suspicious. Because peak_local > 0.98 on every keyframe, 100% of frames are flagged as suspicious, triggering anomaly_behavior = "PERSISTENT".
    ↓
[Stage 4: Unconditional Video Fusion Rule]
EvidenceFusionEngine Video Rule 2 assigns LIKELY_MANIPULATED whenever peak_local ≥ 0.65 and persistent_anomaly == True, lacking the multi-head forgery score and face-overlap gates enforced in image fusion.
    ↓
[Result]
100% False Positive Rate on Authentic C23 Videos.
```

---

## 7. Image-vs-Video Fusion Gap Analysis

| Architectural Dimension | Image Fusion | Video Fusion (Current) | Architectural Gap |
| :--- | :--- | :--- | :--- |
| **Global/Local Conflict Handling** | Routes uncorroborated local peaks against authentic global baseline to **`INDETERMINATE`** (Case C). | Routes persistent local peak unconditionally to **`LIKELY_MANIPULATED`** (Rule 2). | **Critical:** Video lacks conflict resolution to `INDETERMINATE`. |
| **Multi-Head TruFor Corroboration** | Requires both `peak >= 0.70` **AND** `forgery_detection_score >= 0.70`. | Uses only `peak_local >= 0.65`; ignores `forgery_detection_score`. | **Critical:** Video relies entirely on a single localized pixel maximum. |
| **Spatial Face/Subject Overlap** | Requires $\ge 30\%$ spatial overlap between suspicious regions and detected faces/subjects. | Extracts subject tracks but does not enforce spatial overlap as a gating condition for Rule 2. | **Critical:** Background compression block edges trigger video manipulation. |
| **Reliability Tier Requirement** | Requires TruFor reliability tier == `HIGH`. | Does not check reliability tier in Video Rule 2. | **Moderate:** Low-reliability local noise can trigger video manipulation. |
| **Role of Temporal Evidence** | Not applicable (single frame). | Functions as a direct manipulation trigger when combined with peak local score. | **Design Question:** Temporal persistence amplifies static compression artifacts. |

---

## 8. Candidate Architecture A: Spatially-Corroborated Video Fusion

### Overview:
Aligns video fusion with facial bounding geometry by requiring that localized manipulation anomalies must spatially intersect with tracked subject/face regions before declaring video manipulation.

### Design Specification:
- **Required Signals:** `l_peak`, `persistent_anomaly`, `subject_tracks`, `anomaly_overlap_frames`.
- **Decision Sequence:**
  1. If `g_mean >= 0.65` $\rightarrow$ `LIKELY_AI_GENERATED`.
  2. If `l_peak >= 0.65` and `persistent_anomaly == True`:
     - If at least one tracked face or person has `anomaly_overlap_ratio >= 0.40` (overlap on $\ge 40\%$ of sampled timeline):
       $\rightarrow$ `LIKELY_MANIPULATED`.
     - Else (anomalies occur only in background/scenery):
       $\rightarrow$ `INDETERMINATE` (or `LIKELY_AUTHENTIC` if $g\_mean \le 0.35$).
  3. If $g\_mean \le 0.35$ and no face-overlapping persistent anomaly $\rightarrow$ `LIKELY_AUTHENTIC`.

### Analysis:
- **Advantages:** Prevents background macroblock compression artifacts from triggering deepfake verdicts; highly explainable.
- **Disadvantages:** Splicing or background removal manipulations that do not touch faces would be missed; does not solve face-localized compression artifacts (e.g., ringing around face contours).
- **Complexity:** Low; subject track overlap metrics are already computed by `TemporalForensicsService`.
- **Training Required:** None.

---

## 9. Candidate Architecture B: Multi-Head TruFor Corroborated Video Fusion

### Overview:
Requires dual-head agreement from TruFor across the video timeline, combining localized peak manipulation evidence with temporal mean/median whole-image forgery classification.

### Design Specification:
- **Required Signals:** `l_peak`, `local_temporal_mean_forgery_score` ($f_{mean}$), `local_temporal_median_forgery_score` ($f_{med}$), `persistent_anomaly`.
- **Decision Sequence:**
  1. If `g_mean >= 0.65` $\rightarrow$ `LIKELY_AI_GENERATED`.
  2. If `l_peak >= 0.70` and `persistent_anomaly == True`:
     - If $f_{mean} \ge 0.60$ or $f_{med} \ge 0.60$:
       $\rightarrow$ `LIKELY_MANIPULATED`.
     - Else if $g\_mean \le 0.35$ and $f_{mean} < 0.45$:
       $\rightarrow$ `INDETERMINATE` (Conflicting local peak vs authentic whole-frame signals).
  3. If $g\_mean \le 0.35$ and $f_{mean} < 0.45$ $\rightarrow$ `LIKELY_AUTHENTIC`.

### Analysis:
- **Advantages:** Directly filters out isolated high-frequency pixel anomalies that fail to produce elevated whole-frame forgery scores; mirrors Image Fusion Case C.
- **Disadvantages:** Small, subtle facial face-swaps with low whole-frame area coverage may lower $f_{mean}$, increasing false-negative risk.
- **Complexity:** Low; `local_temporal_mean_forgery_score` is already extracted and stored.
- **Training Required:** None.

---

## 10. Candidate Architecture C: Temporal Persistence as Confidence Modulator

### Overview:
Redefines temporal persistence so that it does **not** act as an independent manipulation trigger, but strictly as a **confidence tier amplifier** (`LOW` $\rightarrow$ `MEDIUM` $\rightarrow$ `HIGH`) for verdicts established by multi-module corroboration.

### Design Specification:
- **Required Signals:** `g_mean`, `l_peak`, `f_mean`, `temporal_consistency`, `persistent_anomaly`.
- **Decision Sequence:**
  1. Base verdict is established by multi-modal consensus (UnivFD global + TruFor whole-frame + spatial overlap).
  2. If base consensus is `INDETERMINATE`, temporal persistence cannot convert it to `LIKELY_MANIPULATED`.
  3. If base consensus is `LIKELY_MANIPULATED`, temporal persistence elevates confidence to `HIGH`; transient anomaly lowers confidence to `LOW` or routes to `INDETERMINATE`.

### Analysis:
- **Advantages:** Mathematically prevents temporal accumulation from manufacturing false manipulation verdicts from persistent static noise.
- **Disadvantages:** Requires restructuring the confidence assignment pipeline.
- **Complexity:** Moderate.
- **Training Required:** None.

---

## 11. Candidate Architecture D: Unified Multi-Factor Video Evidence Fusion (Recommended)

### Overview:
A comprehensive synthesis combining spatial face tracking (Candidate A), multi-head TruFor corroboration (Candidate B), and temporal confidence modulation (Candidate C) to achieve exact conceptual symmetry between Image Fusion and Video Fusion.

### Design Specification:

```
[Input: Video Stream Aggregates]
├── Global Synthetic Likelihood: g_mean
├── TruFor Localized Peak Anomaly: l_peak
├── TruFor Temporal Mean Forgery Score: f_mean
├── Tracked Face Anomaly Overlap: face_overlap_ratio
└── Temporal Anomaly Behavior: anomaly_behavior ("PERSISTENT", "INTERMITTENT", "TRANSIENT")

[Decision Logic:]

1. Whole-Frame AI Generation:
   IF g_mean >= 0.65:
       RETURN LIKELY_AI_GENERATED (Confidence: HIGH if persistent else MEDIUM)

2. Corroborated Localized Video Manipulation:
   IF l_peak >= 0.70 AND f_mean >= 0.60 AND face_overlap_ratio >= 0.30 AND anomaly_behavior == "PERSISTENT":
       RETURN LIKELY_MANIPULATED (Confidence: HIGH)

3. Partial / Weakly Supported Localized Anomaly:
   IF l_peak >= 0.65 AND (f_mean >= 0.50 OR face_overlap_ratio >= 0.30) AND anomaly_behavior in ["PERSISTENT", "INTERMITTENT"]:
       IF g_mean <= 0.35:
           RETURN INDETERMINATE (Reason: "Localized anomalies detected but uncorroborated against authentic global baseline")
       ELSE:
           RETURN LIKELY_MANIPULATED (Confidence: MEDIUM)

4. Authentic Video Baseline:
   IF g_mean <= 0.35 AND f_mean < 0.45 AND (l_peak < 0.70 OR face_overlap_ratio < 0.20):
       RETURN LIKELY_AUTHENTIC (Confidence: HIGH if STABLE else MEDIUM)

5. Default Fallback:
   RETURN INDETERMINATE
```

### Comparative Trade-off Matrix:

| Evaluation Dimension | Candidate A (Spatial) | Candidate B (Multi-Head) | Candidate C (Confidence) | Candidate D (Unified - Recommended) |
| :--- | :---: | :---: | :---: | :---: |
| **False-Positive Mitigation (C23)** | Moderate | High | Moderate | **Maximum** |
| **Genuine Deepfake Sensitivity** | High | High | High | **High** |
| **Forensic Explainability** | High | Moderate | High | **Maximum** |
| **Symmetry with Image Fusion** | Partial | Partial | Partial | **Full 1:1 Symmetry** |
| **Risk of False Negatives** | Low | Moderate | Low | **Low-Moderate** |
| **Model Weight Changes** | Zero | Zero | Zero | **Zero** |
| **API Schema Disruption** | Zero | Zero | Zero | **Zero** |
| **Calibration Complexity** | Low | Low | Moderate | **Moderate** |

---

## 12. Recommended Architecture

**Candidate Architecture D (Unified Multi-Factor Video Evidence Fusion)** is formally recommended as the target architecture for future evaluation.

### Justification:
1. **Scientific Principle:** Avoids single-point-of-failure decision triggers by requiring spatial overlap, multi-head agreement, and temporal persistence simultaneously.
2. **Architectural Parity:** Directly restores consistency between Image Fusion and Video Fusion, eliminating the asymmetric vulnerability identified in Phase 10.3B.
3. **No Retraining Required:** Uses only signals already produced by the existing, frozen YOLO26, InsightFace, UnivFD, TruFor, and TemporalForensics modules.
4. **Zero API Disruption:** Fully compatible with existing `AnalysisResponse`, `FinalAssessmentReport`, and frontend Cybernetic UI visualizations.

---

## 13. C0 / C23 / C40 Controlled Experiment Design

To rigorously evaluate the compression sensitivity hypothesis prior to any production deployment, the following controlled multi-tier experiment is specified:

### 1. Sample Selection Protocol
- Select a balanced subset of **60 videos** from FaceForensics++:
  - 30 AUTHENTIC (YouTube originals)
  - 30 MANIPULATED (5 samples each from Deepfakes, DFD, Face2Face, FaceShifter, FaceSwap, NeuralTextures)
- Evaluate each sample across all **3 compression levels**:
  - **Tier 1 (C0):** Raw / lossless uncompressed videos.
  - **Tier 2 (C23):** High quality H.264 compression ($\text{CRF} = 23$).
  - **Tier 3 (C40):** Heavy lossy H.264 compression ($\text{CRF} = 40$).
- Total Evaluations: $60 \times 3 = 180$ video inference passes.

### 2. Required Measurements & Comparisons
For every video at C0, C23, and C40, record:
- UnivFD synthetic probability ($p$)
- TruFor peak local evidence ($e_{max}$)
- TruFor whole-image forgery score ($f$)
- Face spatial overlap ratio ($r_{overlap}$)
- Suspicious frame percentage ($s_{pct}$)
- Decision factor audit trail
- Final classification verdict

### 3. Statistical Hypotheses to Test:
- **$H_1$ (Compression Effect on Authentic TruFor Peak):**
  $$\mu_{e_{max}}(\text{Authentic, C0}) < \mu_{e_{max}}(\text{Authentic, C23}) < \mu_{e_{max}}(\text{Authentic, C40})$$
- **$H_2$ (Separability Improvement Under Unified Fusion):**
  Candidate Architecture D maintains specificity $\ge 90\%$ across C0, C23, and C40, whereas Current Rule 2 drops to near-zero specificity on C23 and C40.

---

## 14. Future Ablation Study Design

To isolate the individual contribution of each forensic signal, an offline 9-configuration ablation matrix is defined:

| Config # | Global UnivFD | TruFor Peak ($l_{peak}$) | TruFor Forgery ($f_{mean}$) | Face Overlap ($r_{overlap}$) | Temporal Persistence | Target Measured Output |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A1** | Active | Disabled | Disabled | Disabled | Disabled | UnivFD standalone accuracy & AUC |
| **A2** | Disabled | Active ($\ge 0.65$) | Disabled | Disabled | Disabled | Peak local standalone FPR & TPR |
| **A3** | Disabled | Disabled | Active ($\ge 0.60$) | Disabled | Disabled | Whole-image forgery score standalone metrics |
| **A4** | Disabled | Active | Disabled | Active ($\ge 0.30$) | Disabled | Effect of spatial face constraint alone |
| **A5** | Disabled | Active | Active | Disabled | Disabled | Multi-head TruFor dual constraint |
| **A6** | Disabled | Active | Disabled | Disabled | Active | Current Video Rule 2 baseline (replicates pilot) |
| **A7** | Disabled | Active | Active | Active | Disabled | Spatial + Multi-head without temporal |
| **A8** | Active | Active | Active | Disabled | Active | Multi-modal without spatial overlap |
| **A9** | Active | Active | Active | Active | Active | **Full Proposed Candidate D Pipeline** |

---

## 15. Validation Protocol

To guarantee scientific integrity and prevent data leakage:
1. **Pilot Isolation:** The 20 videos evaluated in Phase 10.3A must be treated strictly as a **discovery set**.
2. **Independent Tuning Set ($N=100$):** Threshold boundaries and corroboration parameters must be calibrated on an independent 100-video tuning split.
3. **Held-Out Validation Set ($N=200$):** Final verification must be executed on a separate, unseen 200-video test split before any consideration of the full 7,000-video benchmark.
4. **No Metric Cherry-Picking:** All metrics (Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, FPR, FNR, Confusion Matrix) must be reported comprehensively.

---

## 16. Scientific Safeguards

The following boundaries are mandatory:
- **PROHIBITED:** Modifying production code or thresholds during Phase 10.4.
- **PROHIBITED:** Tuning candidate fusion rules directly against the 20 pilot samples to artificially optimize pilot numbers.
- **PROHIBITED:** Reporting simulated threshold sweeps as measured production accuracy.
- **PROHIBITED:** Claiming full-dataset benchmark accuracy from pilot or tuning samples.
- **PROHIBITED:** Unblocking the 7,000-video benchmark prior to independent multi-tier validation.

---

## 17. Implementation Boundary

```
[Phase 10.4: Current Phase]
└── Architecture Proposal & Specification Only (Read-Only Documentation)
         ↓
[Phase 10.5: Future Implementation Phase (Subject to Approval)]
└── Implementation of Candidate Architecture D in isolated development branch
└── Non-breaking unit tests for new decision paths
         ↓
[Phase 10.6: Future Controlled Multi-Tier Validation]
└── Execution of C0 / C23 / C40 controlled experiment (180 passes)
└── Full 9-configuration ablation study
         ↓
[Phase 10.7: Future Formal Benchmark Execution]
└── Execution of calibrated benchmark on independent FaceForensics++ test partition
```

---

## 18. Risks & Mitigations

| Risk | Severity | Mitigation Strategy |
| :--- | :---: | :--- |
| **Increased False Negatives on Subtle Deepfakes** | Moderate | Ensure face overlap threshold ($r_{overlap} \ge 0.30$) is sufficiently permissive for bounding box drift; retain fallback to `INDETERMINATE` rather than `AUTHENTIC`. |
| **Failure on Non-Face Manipulations (Splicing/Inpainting)** | Low-Moderate | Maintain separate image splicing paths; for video, require face overlap only when faces are detected by InsightFace/YOLO26. |
| **Threshold Overfitting to H.264 Codec** | Moderate | Validate against diverse codecs (H.265/HEVC, VP9, AV1) during Phase 10.6 testing. |
| **Pipeline Performance Degradation** | Very Low | All required signals are already computed during frame analysis; fusion logic overhead is $< 1\text{ ms}$. |

---

## 19. Expected Benefits

1. **Massive Reduction in Authentic False Positives:** By filtering uncorroborated background compression artifacts, authentic specificity is projected to increase substantially from the current $0.0\%$.
2. **Robust Explainability:** Every manipulation verdict will have a clear, multi-evidence audit trail (Global + Local + Spatial Face + Temporal).
3. **Architectural Consistency:** Unifies image and video fusion under a single cohesive design framework.
4. **Zero Model Retraining Cost:** Preserves all existing neural network weights and deployment infrastructure.

---

## 20. Explicit Limitations

- This document represents a **design proposal only** and does not alter the behavior of the live application.
- Empirical conclusions regarding compression sensitivity remain bounded to the 20 real FaceForensics++ C23 videos audited in Phases 10.3A and 10.3B.
- Performance projections on C0, C40, or alternate datasets (e.g., DFDC, Celeb-DF) are theoretical until Phase 10.6 execution.

---

## 21. Approval Gate for Future Implementation

Before any source code in `backend/app/fusion/evidence_fusion.py` or `backend/app/analyzers/video_analyzer.py` may be modified in Phase 10.5:
1. Formal user review and approval of this architectural specification.
2. Agreement on Candidate Architecture D as the target design.
3. Explicit authorization to open an isolated development branch for Phase 10.5 implementation.
