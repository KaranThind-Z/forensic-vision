# Tier 1 Failure Mode Analysis Report
**DeepShield AI v2.2.4 Diagnostic Audit on Real-World Distribution**

---

## 1. Failure Taxonomy Summary

| Failure Type | Count | % of Total Media (N=77) | Primary Root Cause |
| :--- | :---: | :---: | :--- |
| **FP_REAL** | 14 | 18.18% | High baseline synthetic score in pristine photos |
| **FN_FAKE** | 8 | 10.39% | High compression suppressing synthetic artifacts (UniVFD < 0.1776) |
| **OOD_REAL** | 6 | 7.79% | Mahalanobis distance threshold exceeded on non-face/unseen camera distribution |
| **OOD_FAKE** | 19 | 24.68% | Mahalanobis distance threshold exceeded on non-face/unseen camera distribution |

Total Prediction Errors: **47** (61.04% of user dataset).

---

## 2. Override Interaction Audit
We audited whether production overrides (Forensic First TruFor, Localization DeCLIP, OOD Escalation, Multi-Crop) contributed to errors or prevented them:
- **Total Samples with Overrides Fired**: 33
- **TruFor Safety Overrides Fired**: 0
- **Localization Overrides Fired**: 1
- **OOD Escalation Overrides Fired**: 25

### Detailed Sample Failure Audit:
| Sample ID | GT | Error Type | Raw Fused Score | Overrides Fired | Correct Without Override? |
| :--- | :--- | :--- | :---: | :--- | :---: |
| `2.png` | REAL | `FP_REAL` | 0.5000 | None | No |
| `20171211_094915.jpg` | REAL | `FP_REAL` | 0.1783 | None | No |
| `3.png` | REAL | `FP_REAL` | 0.5000 | None | No |
| `4.png` | REAL | `FP_REAL` | 0.5000 | None | No |
| `frame-2.png` | REAL | `OOD_REAL` | 0.1642 | ood_escalation, multicrop_override | Yes |
| `frame-4.png` | REAL | `FP_REAL` | 0.1819 | None | No |
| `frame-6.png` | REAL | `FP_REAL` | 0.1815 | None | No |
| `frame-8.png` | REAL | `FP_REAL` | 0.1947 | None | No |
| `frame-9.png` | REAL | `FP_REAL` | 0.1881 | None | No |
| `IMG-20220824-WA0010.jpg` | REAL | `FP_REAL` | 0.0925 | localization_override, heavy_compression_confidence_cap | Yes |
| `IMG-20220824-WA0013.jpg` | REAL | `OOD_REAL` | 0.1159 | ood_escalation, heavy_compression_confidence_cap | Yes |
| `IMG_20201115_170809.jpg` | REAL | `FP_REAL` | 0.5000 | None | No |
| `IMG_20201115_170837.jpg` | REAL | `FP_REAL` | 0.5000 | None | No |
| `IMG_20201115_190726.jpg` | REAL | `FP_REAL` | 0.5000 | None | No |
| `IMG_20201116_152217.jpg` | REAL | `FP_REAL` | 0.6049 | None | No |
| `IMG_20210301_193627.jpg` | REAL | `FP_REAL` | 0.5000 | None | No |
| `IMG_20230726_192413.jpg` | REAL | `OOD_REAL` | 0.1334 | ood_escalation | Yes |
| `IMG_20230726_192521.jpg` | REAL | `OOD_REAL` | 0.1083 | ood_escalation | Yes |
| `IMG_20240831_130047.jpg` | REAL | `OOD_REAL` | 0.0985 | ood_escalation | Yes |
| `IMG_20240831_130115.jpg` | REAL | `OOD_REAL` | 0.1607 | ood_escalation | Yes |
| `006_002_frame_000051.jpg` | FAKE | `FN_FAKE` | 0.1519 | None | No |
| `008_990_frame_000212.jpg` | FAKE | `FN_FAKE` | 0.1736 | None | No |
| `008_990_frame_000318.jpg` | FAKE | `FN_FAKE` | 0.1684 | None | No |
| `013_883_frame_000055.jpg` | FAKE | `OOD_FAKE` | 0.1670 | ood_escalation | No |
| `015_919_frame_000291.jpg` | FAKE | `FN_FAKE` | 0.1648 | None | No |
| `025_067_frame_000124.jpg` | FAKE | `FN_FAKE` | 0.5000 | None | Yes |
| `025_067_frame_000249.jpg` | FAKE | `FN_FAKE` | 0.5000 | None | Yes |
| `ai_abstract_geometric_1791615718049.jpg` | FAKE | `OOD_FAKE` | 0.1685 | ood_escalation | No |
| `ai_animal_owl_1791615569707.jpg` | FAKE | `OOD_FAKE` | 0.1283 | ood_escalation | No |
| `ai_animal_tiger_1791615536348.jpg` | FAKE | `OOD_FAKE` | 0.1203 | ood_escalation | No |
| `ai_animal_whale_1791615604660.jpg` | FAKE | `OOD_FAKE` | 0.1546 | ood_escalation | No |
| `ai_landscape_desert_1791615479386.jpg` | FAKE | `OOD_FAKE` | 0.1327 | ood_escalation | No |
| `ai_landscape_forest_1791615506848.jpg` | FAKE | `OOD_FAKE` | 0.1250 | ood_escalation | No |
| `ai_landscape_mountain_1791615456542.jpg` | FAKE | `OOD_FAKE` | 0.1338 | ood_escalation | No |
| `ai_object_vintage_car_1791615683528.jpg` | FAKE | `OOD_FAKE` | 0.1409 | ood_escalation | No |
| `ai_object_watch_1791615637079.jpg` | FAKE | `OOD_FAKE` | 0.1394 | ood_escalation | No |
| `frame-10 (1).png` | FAKE | `OOD_FAKE` | 0.1640 | ood_escalation | No |
| `frame-10 (2).png` | FAKE | `OOD_FAKE` | 0.1628 | ood_escalation | No |
| `frame-14.png` | FAKE | `FN_FAKE` | 0.5000 | None | Yes |
| `frame-16.png` | FAKE | `OOD_FAKE` | 0.1055 | ood_escalation | No |
| `frame-18.png` | FAKE | `OOD_FAKE` | 0.1056 | ood_escalation | No |
| `frame-25.png` | FAKE | `OOD_FAKE` | 0.1088 | ood_escalation | No |
| `frame-29.png` | FAKE | `OOD_FAKE` | 0.1677 | ood_escalation, multicrop_override | No |
| `frame-4 (1).png` | FAKE | `OOD_FAKE` | 0.1664 | ood_escalation | No |
| `frame-9 (1).png` | FAKE | `OOD_FAKE` | 0.0759 | ood_escalation | No |
| `WhatsApp Image 2026-10-16 at 9.47.10 PM.jpeg` | FAKE | `FN_FAKE` | 0.0756 | heavy_compression_confidence_cap | No |
| `WhatsApp Image 2026-10-16 at 9.47.10 PM1.jpeg` | FAKE | `OOD_FAKE` | 0.1041 | ood_escalation, heavy_compression_confidence_cap | No |
