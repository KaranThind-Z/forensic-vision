# Phase 7 Pre-Hardening System Audit

## Executive Summary
This document provides a comprehensive technical audit of the **Forensic Vision** platform prior to executing **Phase 7: Production Hardening, Security & End-to-End Validation**.

---

## 1. Backend Architecture & Components
- **Framework**: FastAPI (Python 3.13 / Uvicorn ASGI server).
- **Core Modules**:
  - `backend/app/core/config.py`: Central Pydantic `BaseSettings` object (`settings`) managing paths, model checkpoints, thresholds, sampling rates, and heuristic boundaries.
  - `backend/app/core/logging_config.py`: Standard library `logging` configuration with timestamp, level, module, and message format.
  - `backend/app/schemas/analysis.py`: Type-safe Pydantic v2 schemas modeling metadata, quality metrics, detections, face attributes, UnivFD global scores, TruFor localized heatmaps, video temporal stats, and the `FinalAssessmentReport`.
  - `backend/app/services/validation.py`: `ValidationService` performing file extension checks, file size verification, and OpenCV/Pillow scannability checks (black, white, resolution, blur, variance).
  - `backend/app/services/image_service.py`: `ImageService` coordinating image upload processing, annotation rendering, multi-model execution, and evidence fusion.
  - `backend/app/services/video_service.py`: `VideoService` coordinating video upload processing, OpenCV stream inspection, frame sampling, temporal aggregation, and evidence fusion.
  - `backend/app/fusion/evidence_fusion.py`: `EvidenceFusionEngine` performing orthogonal evidence normalization, agreement evaluation, rule-based verdict determination (Cases A–G), confidence rating, and audit trail generation.
  - `backend/app/models/`: Model wrappers for `YOLO26Detector` (Ultralytics), `InsightFaceAnalyzer` (buffalo_l), `UniversalFakeDetector` (CLIP ViT-L/14 linear probe), and `TruForDetector` (dual-branch RGB/noise anomaly localization).

---

## 2. Frontend Architecture & Components
- **Framework**: React 18 with TypeScript and Vite 5.
- **Styling**: Vanilla CSS (`src/index.css`) with modern dark mode, CSS custom properties, and responsive layout.
- **Core Components**:
  - `App.tsx`: Main application shell with navigation, active tab state, and header.
  - `src/pages/ImageAnalysisPage.tsx`: Single-image forensic analysis workflow with drag-and-drop upload and real-time execution.
  - `src/pages/VideoAnalysisPage.tsx`: Multi-frame video temporal forensic analysis workflow with timeline scrubber and tracked subject cards.
  - `src/components/DashboardSections.tsx`: 9 structured dashboard sections:
    1. Validation & Scannability
    2. Visual Inspection (Annotated image overlay)
    3. Content Detection (YOLO26)
    4. Subject Demographic Analysis (InsightFace)
    5. Global Forensics (UnivFD)
    6. Local Forensics (TruFor heatmaps & RGB masks)
    7. Video Temporal Consistency
    8. Explainable Evidence Fusion & Audit Trail
    9. Final Assessment & Scientific Limitations
  - `src/services/api.ts`: Axios client handling multipart file uploads, progress events, and error propagation.
  - `src/types/analysis.ts`: Complete TypeScript interface definitions mapping directly to backend Pydantic schemas.

---

## 3. API Endpoints
| HTTP Method | Path | Purpose | Current Status |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | API Root / System Metadata | Operational |
| `GET` | `/health` | Top-level Health Check | Operational |
| `GET` | `/api/health` | Detailed API & Model Status | Operational |
| `POST` | `/api/analyze/image` | Image Analysis Pipeline | Operational |
| `POST` | `/api/analyze/video` | Video Temporal Analysis Pipeline | Operational |
| `GET` | `/api/results/{filename}` | Serve Annotated Result Images | Operational |
| `GET` | `/api/results/forensic/{analysis_id}/{artifact_name}` | Serve TruFor Heatmaps & Masks | Operational |

---

## 4. Upload & Processing Flow
```
Upload Request (multipart/form-data)
       │
       ▼
1. Validation Gate (Extension whitelist & Byte size check)
       │
       ▼
2. Scannability Inspection (cv2.imdecode / cv2.VideoCapture)
       ├─ If UNSCANNABLE ──► Return immediate UNSCANNABLE response (ML bypassed)
       │
       ▼ (If Scannable)
3. Content Detection (YOLO26 Object/Person Detections)
       │
       ▼
4. Facial Demographic Analysis (InsightFace buffalo_l)
       │
       ▼
5. Global Forensics (UnivFD CLIP ViT-L/14 Synthetic Likelihood)
       │
       ▼
6. Local Forensics (TruFor Anomaly Localization & Heatmaps)
       │
       ▼ (If Video)
7. Temporal Analysis (Flicker, Persistence, & Subject Tracking)
       │
       ▼
8. Explainable Evidence Fusion (EvidenceFusionEngine.fuse())
       │
       ▼
9. Structured Response (AnalysisResponse with FinalAssessmentReport)
```

---

## 5. Model Loading & Lifecycle Flow
- All model adapters (`YOLO26Detector`, `InsightFaceAnalyzer`, `UniversalFakeDetector`, `TruForDetector`) implement the **Singleton Pattern**:
  - `_instance` class attribute caches the instantiated class.
  - Models are loaded into memory on first invocation (or app startup if `ENABLE_ML_ON_STARTUP=True`).
  - Consecutive requests reuse the exact same in-memory model instances without reloading weights.
  - GPU acceleration is used only when `torch.cuda.is_available()` evaluates to `True`, falling back cleanly to CPU without unverified GPU claims.

---

## 6. Storage & Temporary File Handling
- Uploads directory: `uploads/images/`, `uploads/videos/`, `uploads/temporary/`.
- Results directory: `results/`, `results/forensic/{analysis_id}/`.
- Random UUID prefixes are added to prevent filename collisions.
- Current Gaps:
  - Uploaded raw files and intermediate extracted frames accumulate over time without automated cleanup or retention limits.
  - Phase 7 will introduce automated lifecycle cleanup and retention management.

---

## 7. Existing Security Controls & Technical Debt
### Existing Controls
- Whitelist-based extension validation (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.mp4`, `.mov`, `.avi`, `.mkv`).
- Path sanitization via `Path(filename).name` preventing direct directory traversal.
- Media scannability screening catching zero-entropy, corrupt, and solid-color inputs before inference.

### Identified Technical Debt & Hardening Priorities (Phase 7)
1. **Magic Bytes / File Signature Validation**: Currently relies on extension and OpenCV decoding; should verify actual file signatures (magic bytes) to reject extension-spoofed non-media files.
2. **Decompression Bomb Protection**: Pillow `Image.MAX_IMAGE_PIXELS` setting and dimension checks to protect against memory exhaustion from maliciously crafted high-resolution images.
3. **Upload Size & Resource Bounds**: Centralize image pixels, video duration, and frame count limits.
4. **Execution Timeouts**: Wrap long-running image/video analysis in configurable timeouts to prevent hanging tasks.
5. **Concurrency Limits & Queueing**: Prevent server saturation using async semaphores returning `ANALYSIS_BUSY`.
6. **Artifact Whitelisting**: Strictly whitelist allowed artifact filenames (`heatmap.png`, `overlay.png`, `mask.png`, `reliability.png`) and validate `analysis_id` format.
7. **Standardized API Error Contract**: Unified JSON error envelope with error code, message, analysis ID, and retryability flag.
8. **UNSCANNABLE Confidence Correction**: Ensure `UNSCANNABLE` media returns `confidence_level = "NOT_APPLICABLE"` rather than a forensic confidence rating.
9. **Health Status Refinement**: Differentiate `HEALTHY` from `DEGRADED` when one or more models are unavailable.
10. **Documentation**: Provide `.env.example`, `reproducibility.md`, `model_licenses.md`, and `deployment.md`.
