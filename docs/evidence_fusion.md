# FORENSIC VISION — Explainable Evidence Fusion Architecture (Phase 6)

## 1. Overview & Core Philosophy

**FORENSIC VISION** operates on a principled, transparent multi-model evidence synthesis framework. The Evidence Fusion Engine combines independent forensic detection and media inspection signals into a single, cohesive, human-readable, and machine-readable final assessment.

### Core Scientific Principles
1. **Zero Score Averaging**: UniversalFakeDetect (UnivFD) evaluates whole-image synthetic generative artifact distributions, whereas TruFor evaluates sensor noise discrepancies and localized spatial tampering. These are distinct physical phenomena that cannot be collapsed into a single mathematical average.
2. **Explicit Disagreement Handling**:
   - **Case C (Authentic Global + Strong Local Anomaly)**: Classified conservatively as `INDETERMINATE` with the transparent explanation:
     > *"Localized forensic anomalies were detected, but global synthetic evidence is not sufficiently supportive of synthetic generation."*
   - Neither signal is arbitrarily suppressed or forced into binary classification.
3. **Non-Fatal Video Heuristics**: Single-frame compression spikes or transient rendering glitches are classified as `TRANSIENT` and do not produce false-positive manipulation verdicts.
4. **Categorical Assessment Confidence**: Outputs strictly categorical confidence tiers (`HIGH`, `MEDIUM`, `LOW`) rather than deceptive, uncalibrated percentages like "97% confident".
5. **Ethical Terminology & Privacy**: Facial attributes are strictly output as `appearance_based_gender_estimate` and `approximate_age`. Tracked subjects with anomaly overlaps are described cautiously: *"Forensic anomaly overlaps this tracked subject"*.

---

## 2. Normalized Evidence Representation

The engine transforms raw model outputs into structured, normalized evidence summaries:

| Evidence Category | Upstream Module | Primary Indicators & Normalized Fields |
| :--- | :--- | :--- |
| **GLOBAL_EVIDENCE** | UnivFD ViT-L/14 | `synthetic_score`, `classification`, `strength` (`NONE`/`WEAK`/`MODERATE`/`STRONG`), `reliability`, `available` |
| **LOCAL_EVIDENCE** | TruFor CVPR 2023 | `integrity_score`, `peak_local_evidence`, `mean_local_evidence`, `suspicious_pixel_coverage`, `suspicious_region_count`, `strength` (`NO_LOCAL_ANOMALY`/`WEAK`/`MODERATE`/`STRONG`), `reliability`, `available` |
| **TEMPORAL_EVIDENCE** | Video Temporal Engine | `suspicious_frame_percentage`, `global_temporal_mean`, `local_temporal_mean`, `persistent_anomaly`, `intermittent_anomaly`, `transient_anomaly`, `temporal_consistency`, `valid_frame_percentage`, `available` |
| **SUBJECT_EVIDENCE** | YOLO26 + InsightFace | `subject_count`, `subject_types`, `detection_confidence_mean`, `face_visibility_count`, `anomaly_overlap_count`, `track_persistence_summary` |
| **QUALITY_EVIDENCE** | Validation Engine | `scannable`, `resolution`, `blur`, `brightness`, `information_content`, `valid_frame_ratio`, `status` (`GOOD`/`LIMITED`/`POOR`/`UNSCANNABLE`) |

---

## 3. Decision Matrix & Fusion Rules

### Image Fusion Matrix (Cases A – G)

```
                       ┌─────────────────────────────────────────────────────────────┐
                       │                   Global Synthetic Signal                   │
                       │           (UnivFD CLIP ViT-L/14 Linear Probe)               │
                       ├─────────────────────┬───────────────────┬───────────────────┤
                       │  STRONG (>= 0.65)   │ INDET (0.35-0.65) │ AUTHENTIC (<=0.35)│
┌──────────┬───────────┼─────────────────────┼───────────────────┼───────────────────┤
│          │  STRONG   │      CASE A:        │      CASE F:      │      CASE C:      │
│          │ (>= 0.65) │ LIKELY_AI_GENERATED │ LIKELY_MANIPULATED│   INDETERMINATE   │
│          ├───────────┼─────────────────────┼───────────────────┼───────────────────┤
│  Local   │ MODERATE  │      CASE A:        │      CASE F:      │      CASE D:      │
│Forensics │(0.55-0.65)│ LIKELY_AI_GENERATED │   INDETERMINATE   │   INDETERMINATE   │
│ (TruFor) ├───────────┼─────────────────────┼───────────────────┼───────────────────┤
│          │   WEAK    │      CASE B:        │      CASE F:      │      CASE E:      │
│          │(0.40-0.55)│ LIKELY_AI_GENERATED │   INDETERMINATE   │  LIKELY_AUTHENTIC │
│          ├───────────┼─────────────────────┼───────────────────┼───────────────────┤
│          │   NONE    │      CASE B:        │      CASE F:      │      CASE G:      │
│          │ (< 0.40)  │ LIKELY_AI_GENERATED │   INDETERMINATE   │  LIKELY_AUTHENTIC │
└──────────┴───────────┴─────────────────────┴───────────────────┴───────────────────┘
```

### Video Temporal Fusion Rules
- **Persistent Anomalies ($\ge 2$ consecutive frames, $> 30\%$ frames)**: Confirms temporal persistence; strengthens `LIKELY_AI_GENERATED` or `LIKELY_MANIPULATED` classification.
- **Transient Anomalies (Single frame spike)**: Classified as `TRANSIENT` and defaults conservatively to `INDETERMINATE` (or `LIKELY_AUTHENTIC` if global signal is authentic and localized evidence is weak).
- **Intermittent Anomalies**: Handled with cautionary notes highlighting non-consecutive frame irregularities.
- **Insufficient Valid Frames ($< 60\%$ valid frame ratio)**: Yields `INDETERMINATE` without fabricating missing data.

---

## 4. Assessment Confidence & Agreement States

### Agreement States
- `STRONG_AGREEMENT`: Global and local models both converge on synthetic/manipulated signals (or both indicate authentic), reinforced by stable temporal consistency.
- `PARTIAL_AGREEMENT`: One model exhibits a clear signal while the other shows neutral or weak background fluctuations.
- `CONFLICTING`: Global model indicates authentic representations while local model detects strong localized pixel tampering anomalies.
- `INSUFFICIENT`: Key forensic models were unavailable or media quality was severely compromised.

### Confidence Tiers
- **HIGH**: Strong agreement + High model reliability tier + Good media quality + Valid frame ratio $\ge 80\%$.
- **MEDIUM**: Partial agreement or moderate signal strength + Good/Limited media quality.
- **LOW**: Conflicting signals, insufficient evidence, poor quality, or weak signals.

---

## 5. Audit Trail & Explainability

Every assessment generates a structured `decision_factors` array storing each module's input and its directional influence:

```json
{
  "decision_factors": [
    {
      "source": "UnivFD Global",
      "finding": "Low whole-image synthetic likelihood (14.2%)",
      "influence": "negative"
    },
    {
      "source": "TruFor Local",
      "finding": "Strong localized pixel tampering anomaly (peak evidence: 0.94, 1 region(s))",
      "influence": "positive"
    }
  ]
}
```

---

## 6. Centralized Threshold Configuration

All decision thresholds are located in `backend/app/core/config.py` and labeled as application heuristics:

```python
# Application Heuristics (Not Scientifically Calibrated Probabilities)
FORENSIC_GLOBAL_AUTHENTIC_THRESHOLD = 0.35
FORENSIC_GLOBAL_SYNTHETIC_THRESHOLD = 0.65
LOCAL_ANOMALY_WEAK_THRESHOLD = 0.40
LOCAL_ANOMALY_MODERATE_THRESHOLD = 0.55
LOCAL_ANOMALY_STRONG_THRESHOLD = 0.65
LOCAL_ANOMALY_MIN_PIXEL_COVERAGE_STRONG = 0.005
TEMPORAL_PERSISTENCE_MIN_FRAMES = 2
TEMPORAL_SUSPICIOUS_FRAME_RATIO = 0.30
CONFIDENCE_MIN_VALID_FRAME_RATIO = 0.60
```
