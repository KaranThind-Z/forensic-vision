# 🛡️ FORENSIC VISION — PHASE 9 BENCHMARK EVALUATION REPORT
**Generated:** 2026-09-13T12:25:54.220395 | **Manifest:** FaceForensics++ C23 20-Sample Benchmark Pilot Manifest (v1.0.0)

---

## 1. Executive Summary & Benchmark Status

- **Total Evaluated Samples:** `20`
- **Overall Multi-Class Accuracy:** `50.00%`
- **Macro F1-Score:** `0.3333`
- **Indeterminate Predictions:** `0`
- **Unscannable Filtered:** `0`

## 2. Dataset Composition & Integrity

| Category / Class | Sample Count | Percentage of Total |
| :--- | :---: | :---: |
| **Ground Truth: AUTHENTIC** | 10 | 50.0% |
| **Ground Truth: MANIPULATED** | 10 | 50.0% |
| *Modality: Video* | 20 | 100.0% |

## 3. Operational Performance (Frozen Thresholds)

| Class | Support | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **AUTHENTIC** | 10 | 0.0000 | 0.0000 | 0.0000 |
| **MANIPULATED** | 10 | 0.5000 | 1.0000 | 0.6667 |
| **AI_GENERATED** | 0 | 0.0000 | 0.0000 | 0.0000 |

## 4. Confusion Matrix

### 🔲 Multi-Class Confusion Matrix
*Total Evaluated Samples: 20*

| Ground Truth \ Predicted | AUTHENTIC | MANIPULATED | AI_GENERATED | INDETERMINATE | UNSCANNABLE | ERROR | Total Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AUTHENTIC** | 0 | 10 | 0 | 0 | 0 | 0 | **10** |
| **MANIPULATED** | 0 | 10 | 0 | 0 | 0 | 0 | **10** |
| **AI_GENERATED** | 0 | 0 | 0 | 0 | 0 | 0 | **0** |

## 5. Model-Isolated Performance Breakdown

| Module / Detector | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UnivFD Global Alone** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | N/A | N/A |
| **TruFor Local Alone** | 0.5000 | 0.5000 | 1.0000 | 0.0000 | 0.6667 | 0.6900 | 0.6007 |
| **Final Fusion System** | 0.5000 | 0.5000 | 1.0000 | 0.0000 | 0.6667 | N/A | N/A |

## 6. Confidence Tier Empirical Reliability Audit
*Note: Empirical accuracy measures actual correctness within each tier; it is NOT a calibrated Bayesian probability.*

| Confidence Tier | Total Samples | Correct | Incorrect | Indeterminate | Empirical Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HIGH** | 19 | 10 | 9 | 0 | **52.6%** |
| **MEDIUM** | 1 | 0 | 1 | 0 | **0.0%** |

## 7. Error & Failure Case Analysis

### Failure Mechanism Distribution:

| Identified Failure Mechanism | Incident Count |
| :--- | :---: |
| `MECH_EDGE_TEXTURE_FALSE_ALARM` | 10 |

### Detailed Failure Incident Table (Top 10):

| Sample ID | Ground Truth | Final Verdict | Failure Mechanism | Root Cause Notes |
| :--- | :--- | :--- | :--- | :--- |
| `FFPP_C23_ORIG_000` | **AUTHENTIC** | `LIKELY_MANIPULATED` | `FailureMechanism.MECH_EDGE_TEXTURE_FALSE_ALARM` | High TruFor localized peak anomaly on authentic media against low global synthetic baseline. |
| `FFPP_C23_ORIG_001` | **AUTHENTIC** | `LIKELY_MANIPULATED` | `FailureMechanism.MECH_EDGE_TEXTURE_FALSE_ALARM` | High TruFor localized peak anomaly on authentic media against low global synthetic baseline. |
| `FFPP_C23_ORIG_002` | **AUTHENTIC** | `LIKELY_MANIPULATED` | `FailureMechanism.MECH_EDGE_TEXTURE_FALSE_ALARM` | High TruFor localized peak anomaly on authentic media against low global synthetic baseline. |
| `FFPP_C23_ORIG_003` | **AUTHENTIC** | `LIKELY_MANIPULATED` | `FailureMechanism.MECH_EDGE_TEXTURE_FALSE_ALARM` | High TruFor localized peak anomaly on authentic media against low global synthetic baseline. |
| `FFPP_C23_ORIG_004` | **AUTHENTIC** | `LIKELY_MANIPULATED` | `FailureMechanism.MECH_EDGE_TEXTURE_FALSE_ALARM` | High TruFor localized peak anomaly on authentic media against low global synthetic baseline. |
| `FFPP_C23_ORIG_005` | **AUTHENTIC** | `LIKELY_MANIPULATED` | `FailureMechanism.MECH_EDGE_TEXTURE_FALSE_ALARM` | High TruFor localized peak anomaly on authentic media against low global synthetic baseline. |
| `FFPP_C23_ORIG_006` | **AUTHENTIC** | `LIKELY_MANIPULATED` | `FailureMechanism.MECH_EDGE_TEXTURE_FALSE_ALARM` | High TruFor localized peak anomaly on authentic media against low global synthetic baseline. |
| `FFPP_C23_ORIG_007` | **AUTHENTIC** | `LIKELY_MANIPULATED` | `FailureMechanism.MECH_EDGE_TEXTURE_FALSE_ALARM` | High TruFor localized peak anomaly on authentic media against low global synthetic baseline. |
| `FFPP_C23_ORIG_008` | **AUTHENTIC** | `LIKELY_MANIPULATED` | `FailureMechanism.MECH_EDGE_TEXTURE_FALSE_ALARM` | High TruFor localized peak anomaly on authentic media against low global synthetic baseline. |
| `FFPP_C23_ORIG_009` | **AUTHENTIC** | `LIKELY_MANIPULATED` | `FailureMechanism.MECH_EDGE_TEXTURE_FALSE_ALARM` | High TruFor localized peak anomaly on authentic media against low global synthetic baseline. |

## 8. Scientific Scope, Limitations & Compliance
- **Non-Fabrication Policy**: All metrics are strictly derived from verified ground-truth labels and real detector inference.
- **Frozen Pipeline**: Model weights, thresholds, and fusion rules were held constant throughout evaluation.
- **Environmental Generalizability**: Accuracy on external datasets may vary based on video compression, lighting, and camera hardware.
