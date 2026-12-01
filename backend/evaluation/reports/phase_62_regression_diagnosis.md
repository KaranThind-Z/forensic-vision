# Phase 62: Regression Diagnosis Report
**Component:** Evidence Fusion & Override Hierarchy Diagnostics  
**Date:** 2026-10-11  
**Author:** Senior ML Engineer & Regression Diagnostician  
**Status:** DIAGNOSIS COMPLETE (Report Only — No Production Code Changes)

---

## Executive Summary

Following recent enhancements (Phase 54 Forensic First Override and Phase 60 Multi-Crop Anatomical Face Analysis), a critical false-positive regression occurred where authentic media was being systematically classified as `LIKELY_MANIPULATED` with `HIGH` confidence.

Diagnostic testing across 10 controlled samples (5 authentic, 5 synthetic/manipulated) successfully reproduced the regression and isolated the causal override mechanism:
1. **Primary Regression Cause:** The **Phase 54 Forensic First Override** (`TRUFOR_FORENSIC_THRESHOLD >= 0.85` / `TRUFOR_CONFLICT_THRESHOLD >= 0.70`) in `backend/app/fusion/evidence_fusion.py` (lines 974–1021).
   - This rule uses `local_forensics.max_manipulation_score`, which is computed as `np.max(loc_map)` (a single-pixel peak over the entire image grid).
   - Real camera frames and compressed video frames routinely exhibit single-pixel compression/edge artifacts exceeding $0.92$–$0.97$, unconditionally triggering the override and overriding authentic global scores (`fused_score < 0.1776`) to `LIKELY_MANIPULATED`.
2. **Secondary False-Positive Contributor:** The **Phase 60 Multi-Crop Anatomical Analysis** in `backend/app/services/image_service.py` (lines 307–338).
   - GenD on tight sub-anatomical crops (mouth and eye crops) suffers from out-of-distribution feature distortion, regularly outputting $1.0000$ on clean human mouths and eyes.
   - `best_face_score = max(face_max_scores)` escalates `gend_score` to $1.0000$ and triggers the `Localized facial reenactment detected` flag on authentic faces.
3. **Localization Override:** The Phase 44 Object Localization Override (`coverage > 0.70`) did **not** trigger on any authentic samples (peak coverage was $29.1\% \le 70\%$).

---

## Priority 0 — Reproduction

The pipeline was executed against all 10 evaluation samples under the active configuration:

| Category | Filename | Baseline Verdict | Baseline Confidence | Fused Score | Fired Override |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Real** | `00002.jpg` | **LIKELY_MANIPULATED** | HIGH | 0.1314 | Forensic First (`trufor_peak=0.9293`) |
| **Real** | `00016real11.jpg` | **LIKELY_MANIPULATED** | HIGH | 0.1670 | Forensic First (`trufor_peak=0.9768`) & Multi-Crop Reenact |
| **Real** | `01260.jpg` | **LIKELY_MANIPULATED** | HIGH | 0.1684 | Forensic First (`trufor_peak=0.9575`) |
| **Real** | `WIN_20260728_11_20_18_Pro.jpg` | LIKELY_AUTHENTIC | MEDIUM | 0.1573 | Multi-Crop Reenact Flag (Damped to 0.1573) |
| **Real** | `WIN_20260728_11_20_19_Pro.jpg` | LIKELY_AUTHENTIC | MEDIUM | 0.1553 | Multi-Crop Reenact Flag (Damped to 0.1553) |
| **Fake** | `ai_animal_tiger.jpg` | **LIKELY_MANIPULATED** | HIGH | 0.1203 | Forensic First (`trufor_peak=0.9678`) |
| **Fake** | `ai_animal_whale.jpg` | **LIKELY_MANIPULATED** | HIGH | 0.1546 | Forensic First (`trufor_peak=0.9832`) |
| **Fake** | `ai_object_vintage_car.jpg` | **LIKELY_MANIPULATED** | HIGH | 0.1409 | Forensic First (`trufor_peak=0.9631`) |
| **Fake** | `ai_object_watch.jpg` | **LIKELY_MANIPULATED** | HIGH | 0.1394 | Forensic First (`trufor_peak=0.9525`) |
| **Fake** | `ffpp_deepfakes_500_592.jpg` | **LIKELY_MANIPULATED** | HIGH | 0.1934 | Forensic First & Threshold ($0.1934 \ge 0.1776$) |

### Reproduction Findings:
- On `00002.jpg`, `00016real11.jpg`, and `01260.jpg` (authentic FaceForensics++ benchmark frames), UniVFD correctly predicted authentic ($0.2146$, $0.2727$, $0.2749$), and ensemble fused scores were safely below the decision threshold ($0.1314, 0.1670, 0.1684 < 0.1776$).
- However, TruFor's single-pixel peak evidence reached $0.9293$, $0.9768$, and $0.9575$.
- **The Forensic First override intercepted the authentic verdict and forcefully overturned it to `LIKELY_MANIPULATED` with `HIGH` confidence.**
- On `WIN_..._18_Pro` and `WIN_..._19_Pro`, TruFor peak evidence was low ($0.2660, 0.2386$), so Forensic First did not fire. However, Multi-Crop generated a false localized reenactment flag on mouth/eye subcrops and inflated GenD to $1.0000$.

---

## Priority 1 — Isolation of Override Rules

Each override rule was independently disabled to isolate its exact contribution to the false-positive verdicts:

### Test Matrix

| Sample | Baseline | Test A: MULTICROP_ENABLED = False | Test B: FORENSIC_FIRST = False | Test C: LOCALIZATION_OVERRIDE = False |
| :--- | :--- | :--- | :--- | :--- |
| `00002.jpg` (Real) | LIKELY_MANIPULATED | **LIKELY_MANIPULATED** (TruFor ov) | **LIKELY_AUTHENTIC** | **LIKELY_MANIPULATED** (TruFor ov) |
| `00016real11.jpg` (Real) | LIKELY_MANIPULATED | **LIKELY_MANIPULATED** (TruFor ov) | **LIKELY_AUTHENTIC** | **LIKELY_MANIPULATED** (TruFor ov) |
| `01260.jpg` (Real) | LIKELY_MANIPULATED | **LIKELY_MANIPULATED** (TruFor ov) | **LIKELY_AUTHENTIC** | **LIKELY_MANIPULATED** (TruFor ov) |
| `WIN_..._18_Pro.jpg` (Real) | LIKELY_AUTHENTIC | **LIKELY_AUTHENTIC** | **LIKELY_AUTHENTIC** | **LIKELY_AUTHENTIC** |
| `WIN_..._19_Pro.jpg` (Real) | LIKELY_AUTHENTIC | **LIKELY_AUTHENTIC** | **LIKELY_AUTHENTIC** | **LIKELY_AUTHENTIC** |
| `ai_animal_tiger.jpg` (Fake) | LIKELY_MANIPULATED | LIKELY_MANIPULATED | *LIKELY_AUTHENTIC* | LIKELY_MANIPULATED |
| `ai_animal_whale.jpg` (Fake) | LIKELY_MANIPULATED | LIKELY_MANIPULATED | *LIKELY_AUTHENTIC* | LIKELY_MANIPULATED |
| `ai_object_vintage_car.jpg` (Fake) | LIKELY_MANIPULATED | LIKELY_MANIPULATED | *LIKELY_AUTHENTIC* | LIKELY_MANIPULATED |
| `ai_object_watch.jpg` (Fake) | LIKELY_MANIPULATED | LIKELY_MANIPULATED | *LIKELY_AUTHENTIC* | LIKELY_MANIPULATED |
| `ffpp_deepfakes_500_592.jpg` (Fake) | LIKELY_MANIPULATED | LIKELY_MANIPULATED | **LIKELY_MANIPULATED** | LIKELY_MANIPULATED |

### Isolation Conclusions:
1. **Test A (`MULTICROP_ENABLED = False`):**
   - Did **NOT** fix the false positives on `00002.jpg`, `00016real11.jpg`, or `01260.jpg`. All 3 remained `LIKELY_MANIPULATED` because the Forensic First override still fired.
2. **Test B (`FORENSIC_FIRST_OVERRIDE_ENABLED = False`):**
   - **Completely removed 100% of the false positives on real images** (5/5 real images classified as `LIKELY_AUTHENTIC`).
   - However, disabling Forensic First outright caused 4 non-face AI generation fakes (`ai_animal_tiger`, `ai_animal_whale`, `ai_object_vintage_car`, `ai_object_watch`) to flip to `LIKELY_AUTHENTIC`, because their UniVFD scores were below threshold and GenD only runs on detected faces.
3. **Test C (`LOCALIZATION_OVERRIDE_ENABLED = False`):**
   - Produced identical results to baseline. The object localization override did not trigger on any test samples.

---

## Priority 2 — Forensic Analysis of the False Positives

Granular breakdown of forensic detector signals across all 5 authentic test samples:

| Sample | UniVFD Score | GenD Score (Status) | TruFor Peak Evidence | Multi-Crop Delta (full vs mouth vs eye) | Localization Max Coverage | Fired Override |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `00002.jpg` | 0.2146 | 1.0000 (Suppressed: face conf 0.60 < 0.85) | **0.9293** | Full: 1.00, Mouth: 1.00, Eyes: 0.0002 (Delta: 0.00) | 23.8% | **Phase 54 Forensic First** |
| `00016real11.jpg` | 0.2727 | 1.0000 (Suppressed: face conf 0.48 < 0.85) | **0.9768** | Full: 0.006, Mouth: 1.00, Eyes: 0.014 (Delta: **0.9939**) | 15.4% | **Phase 54 Forensic First** & Multi-Crop Flag |
| `01260.jpg` | 0.2749 | 1.0000 (Suppressed: face conf 0.58 < 0.85) | **0.9575** | Full: 0.995, Mouth: 1.00, Eyes: 1.00 (Delta: 0.005) | 14.5% | **Phase 54 Forensic First** |
| `WIN_..._18_Pro.jpg` | 0.1492 | 1.0000 (Damped 0.5: wide shot face) | 0.2660 | Full: 1.00, Mouth: 1.00, Eyes: 0.007 (Secondary face: $\Delta \ge 0.35$) | 29.1% | **Phase 60 Multi-Crop Flag** |
| `WIN_..._19_Pro.jpg` | 0.1448 | 1.0000 (Damped 0.5: wide shot face) | 0.2386 | Full: 0.998, Mouth: 0.004, Eyes: 0.996 (Secondary face: $\Delta \ge 0.35$) | 26.6% | **Phase 60 Multi-Crop Flag** |

---

## Priority 3 — Root Cause Hypotheses

### 1. Root Cause 1: Inherently Flawed Definition of `trufor_peak` (Phase 54)
- **Mechanism:** In `backend/app/fusion/evidence_fusion.py` line 987:
  ```python
  trufor_peak = float(local_forensics.max_manipulation_score)
  ```
  In `backend/app/analyzers/local_forensic_analyzer.py` line 108:
  ```python
  max_manip_score = float(np.max(loc_map))
  ```
- **Flaw:** `np.max(loc_map)` takes the extreme maximum over all $H \times W$ pixels. On authentic natural images and video frames, high-frequency image edges, compression block boundaries (especially JPEG Q<95), and sensor shot noise routinely produce solitary pixels with localization values $\ge 0.90$.
- **Why Video Did Not Fail the Same Way:** In line 984, video processing uses `local_forensics.forgery_detection_score` (the whole-image calibrated classification score from TruFor's MLP head, typically $\le 0.45$ on real media). But the image path inappropriately evaluated `max_manipulation_score` (single-pixel peak).
- **Result:** Any image where a single pixel reached $0.85$ (or $0.70$ during conflict) had its verdict unconditionally elevated to `LIKELY_MANIPULATED` with `HIGH` confidence, bypassing the fused ensemble score entirely.

### 2. Root Cause 2: Extreme Out-Of-Distribution Sensitivity in Multi-Crop GenD (Phase 60)
- **Mechanism:** `ContentAnalyzer.extract_face_multicrop` crops small boxes centered around mouth ($60\% \times 60\%$) and eyes ($100\% \times 50\%$) and resizes them to $224 \times 224$.
- **Flaw:** GenD (CLIP ViT-L/14) was trained on full-face bounding boxes and whole images. Isolated facial sub-regions (e.g., an extreme close-up of a human mouth or eyes) lack anatomical context, producing severe out-of-distribution feature activations that max out GenD's sigmoid head to $0.999$–$1.0000$.
- **Consequence:** 
  1. `best_face_score = max(face_max_scores)` escalated `gend_score` to $1.0000$ on clean human faces.
  2. Sub-region differences (e.g. mouth scoring $1.0000$ vs full face scoring $0.0061$ on `00016real11.jpg`) yielded a delta of $0.9939 \ge 0.35$, spuriously triggering the `Localized facial reenactment detected` flag.

### 3. Localization Override Assessment (Phase 44)
- The Object Localization Override (`coverage > 0.70`) is functioning correctly as designed. It evaluates connected-component cluster coverage on detected objects and did not fire on any authentic sample.

---

## Actionable Recommendations for Resolution (Phase 63)

> [!IMPORTANT]
> In accordance with HARD RULES, no production code modifications or git commits have been made during this diagnostic phase.

When implementing the fix in the subsequent phase:
1. **Patch Forensic First Override (`evidence_fusion.py`):**
   - Discontinue using `max_manipulation_score` (single-pixel peak) as the override trigger for images.
   - Use `local_forensics.forgery_detection_score` (model-level calibrated forgery score) or require BOTH `forgery_detection_score >= 0.75` AND a minimum cluster area (e.g. connected component area $\ge 500\text{ px}$ with mean evidence $\ge 0.85$).
2. **Constrain Multi-Crop Escalation (`image_service.py` & `global_forensics.py`):**
   - Do NOT allow isolated mouth/eye crops to unilaterally escalate whole-image `gend_score` to $1.0000$ without corroboration from the full face or UniVFD.
   - Require full face crop score $\ge 0.50$ before sub-crop reenactment escalation can influence the ensemble voting.
3. **Formalize Configuration Flags (`config.py`):**
   - Add explicit toggle flags `FORENSIC_FIRST_OVERRIDE_ENABLED: bool` and `LOCALIZATION_OVERRIDE_ENABLED: bool` to `settings` so regression isolation can be toggled without runtime patching.
