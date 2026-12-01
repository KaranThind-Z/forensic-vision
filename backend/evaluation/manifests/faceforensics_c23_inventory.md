# FaceForensics++ C23 Real Dataset Inventory & Manifest Summary

- **Dataset Root**: `D:\AutoCAD 2022\archive\FaceForensics++_C23`
- **Total Media Files Discovered**: 7000
- **Compression Level**: C23 (H.264 constrained baseline, crf 23)
- **Manifest File**: `faceforensics_c23_manifest.json`
- **Generation Timestamp**: 2026-09-13 11:16:10

---

## 📊 Category Breakdown

| Category | Number of Files | Media Type | Ground Truth | Manipulation Type | Generator Family |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `original` | 1000 | `video` | **AUTHENTIC** | `none` | Camera_Original |
| `Deepfakes` | 1000 | `video` | **MANIPULATED** | `face_swap` | Deepfakes_Autoencoder |
| `DeepFakeDetection` | 1000 | `video` | **MANIPULATED** | `face_swap` | Google_Jigsaw_DFD |
| `Face2Face` | 1000 | `video` | **MANIPULATED** | `expression_reenactment` | Face2Face |
| `FaceShifter` | 1000 | `video` | **MANIPULATED** | `face_swap` | FaceShifter_AEI_Net |
| `FaceSwap` | 1000 | `video` | **MANIPULATED** | `face_swap` | FaceSwap_Graphics |
| `NeuralTextures` | 1000 | `video` | **MANIPULATED** | `expression_reenactment` | NeuralTextures |
| **TOTAL** | **7000** | `video` | **1,000 AUTHENTIC / 6,000 MANIPULATED** | — | — |

---

## 🔒 Integrity & Leakage Verification

- **Missing / Nonexistent Files**: 0
- **Duplicate Sample IDs**: 0
- **Duplicate Media Paths**: 0
- **Unique SHA-256 Hashes**: 7000 / 7000 (100% distinct)
- **Cross-Class Hash Collisions**: 0
- **Official Split Information**: Official train/val/test split metadata was not supplied in the local directory; all 7,000 items are structured for full benchmark evaluation.
- **Underlying Source Material Pairing**: FaceForensics++ naturally synthesizes manipulations from source videos in `original`. Each manipulated sample records its original source reference via `parent_sample_id` (e.g. `FFPP_C23_ORIG_000` for `000_003.mp4`).

---

## ⚖️ Scientific Integrity Note

> **THIS MANIFEST WAS GENERATED FROM THE REAL FACEFORENSICS++ C23 MEDIA PRESENT ON DISK.**
> **NO MODEL PREDICTIONS OR BENCHMARK METRICS WERE USED TO CREATE GROUND TRUTH.**
