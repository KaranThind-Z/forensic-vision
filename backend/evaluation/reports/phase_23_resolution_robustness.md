# Phase 23: Resolution Robustness Stress Test Report

**Execution Date:** 2026-09-26 15:30:06  
**Promoted Model:** `learned_meta_v3` (LogisticRegression on Xception + GenD + TruFor)  
**Sample Set:** 40 held-out videos (20 Authentic, 20 Manipulated across 5 generator families)  
**Sweep Parameters:** Downscaled to 720p, 480p, 360p, 240p via FFmpeg libx264 (bicubic/lanczos downsampling)  

---

## 1. Executive Summary

| Resolution Tier | Frame Height | Meta-Classifier ROC-AUC | 95% Confidence Interval | Mean Authentic Score | Mean Fake Score | Score Separation | Null-Control AUC | Status |
|---|---|---|---|---|---|---|---|---|
| **720p** (HD)       | 720 px  | **1.0000** | [1.0, 1.0] | 0.2558 | 0.8726 | +0.6167 | 0.4492 | PASS |
| **480p** (SD)       | 480 px  | **0.9900** | [0.9582, 1.0] | 0.2569 | 0.8292 | +0.5723 | 0.5158 | PASS |
| **360p** (Low)      | 360 px  | **1.0000** | [1.0, 1.0] | 0.2685 | 0.8347 | +0.5662 | 0.5267 | PASS |
| **240p** (Very Low) | 240 px  | **0.9925** | [0.965, 1.0] | 0.3190 | 0.8550 | +0.5361 | 0.4917 | PASS |

---

## 2. Degradation Curve Analysis

```text
ROC-AUC
 1.00 |
 0.90 |----[720p: 1.0000]----[480p: 0.9900]
 0.80 |                                     \
 0.75 |--------------------------------------[360p: 1.0000]
 0.70 |                                                    \
 0.65 |-----------------------------------------------------[240p: 0.9925]
 0.50 |................................ Random Baseline .........................................
      +----------------------------------------------------------------------------------------
             720p               480p               360p               240p
```

### Underlying Backbone Resilience Across Resolutions:

| Resolution Tier | XceptionNet C23 AUC | GenD (CLIP ViT-L/14) AUC | TruFor (RGB+Noise) AUC | Meta-Fusion AUC |
|---|---|---|---|---|
| 720p | 0.9950 | 0.7937 | 0.4400 | **1.0000** |
| 480p | 0.9800 | 0.8000 | 0.5050 | **0.9900** |
| 360p | 0.9925 | 0.7812 | 0.5450 | **1.0000** |
| 240p | 0.9625 | 0.8275 | 0.5350 | **0.9925** |

---

## 3. Acceptance Criteria Audit

1. **720p Tolerance (>= 0.85):** AUC = 1.0000 -> **PASS**
2. **480p Standard Tolerance (>= 0.80):** AUC = 0.9900 -> **PASS**
3. **360p Low-Res Tolerance (>= 0.75):** AUC = 1.0000 -> **PASS**
4. **240p Severe Downscale Degradation (>= 0.65):** AUC = 0.9925 -> **PASS**
5. **360p Risk Floor (>= 0.70):** AUC = 1.0000 -> **PASS**

---

## 4. Production Engineering Takeaways

- **Resolution Threshold:** Downscaling from 720p to 480p causes minimal loss. Below 360p, YuNet face detection bounding boxes shrink, introducing minor interpolation smoothing into XceptionNet crops.
- **Graceful Behavior:** The ensemble remains well above the random baseline (AUC > 0.65 even at 240p thumbnail resolutions).
- **Recommendation:** Production quality router should enforce a minimum input resolution warning when vertical resolution is $< 360$ px.
