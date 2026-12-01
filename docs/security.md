# Production Security Controls & Threat Mitigations

## Overview
This document specifies the security architecture, threat model, defense-in-depth protections, and input validation protocols enforced across the **Forensic Vision** platform.

---

## 1. Input Validation & Upload Hardening

### 1.1 Magic-Byte / File Signature Verification
- **Protection**: Extension spoofing (e.g. renaming executable malware or HTML/JS payloads to `.jpg` or `.mp4`) is actively detected and rejected before entering pipeline processors.
- **Enforced Signatures**:
  - **JPEG**: `\xff\xd8\xff`
  - **PNG**: `\x89PNG\r\n\x1a\n`
  - **WebP**: `RIFF....WEBP`
  - **BMP**: `BM`
  - **MP4 / MOV**: `ftyp`, `moov`, `mdat` headers
  - **AVI**: `RIFF....AVI `
  - **MKV / WebM**: `\x1a\x45\xdf\xa3`
- **Explicit Signature Blocks**:
  - Windows PE Executables / DLLs (`MZ`)
  - Linux ELF Binaries (`\x7fELF`)
  - HTML / Scripts (`<!DOCTYPE`, `<html`, `<?php`, `#!/`)
- **HTTP Response**: `400 Bad Request` with error code `UNSUPPORTED_MEDIA`.

### 1.2 Resource Constraints & Size Limits
Centralized in `backend/app/core/config.py`:
- `MAX_IMAGE_SIZE_MB = 50`: Rejected with `413 Payload Too Large` (`FILE_TOO_LARGE`).
- `MAX_VIDEO_SIZE_MB = 500`: Rejected with `413 Payload Too Large` (`FILE_TOO_LARGE`).
- `MAX_IMAGE_PIXELS = 50_000_000` (50 Megapixels max) and `MAX_IMAGE_DIMENSION = 10000px`: Protects against Pillow decompression bombs and RAM exhaustion.
- `MAX_VIDEO_DURATION_SECONDS = 300.0` (5 minutes max) and `MAX_VIDEO_FRAMES = 15000`: Protects against pathological video container bombs.

---

## 2. Filesystem Protection & Path Traversal Prevention

### 2.1 Server-Side Storage Isolation
- Client-supplied filenames are **never** used as filesystem paths.
- Filenames are sanitized via `ValidationService.sanitize_filename` (stripping directory separators, null bytes, and traversal tokens `../`).
- Unique storage paths are generated using randomized UUIDs: `{uuid.hex}_{safe_name}`.

### 2.2 Artifact Endpoint Containment
- Endpoints serving results (`/api/results/{filename}`) and forensic artifacts (`/api/results/forensic/{analysis_id}/{artifact_name}`) enforce:
  1. Regex validation: `analysis_id` matching `^[a-zA-Z0-9_-]{1,64}$`.
  2. Artifact name whitelist: strictly `heatmap.png`, `overlay.png`, `mask.png`, `reliability.png`, or `frame_*.png`.
  3. Absolute path containment: `resolved_path.startswith(settings.RESULTS_DIR.resolve())`.
  4. Attempted directory traversal (`../../etc/passwd` or `..%2F..%2Fsecret`) triggers `400 Bad Request` / `403 Forbidden`.

---

## 3. Concurrency & Execution Resilience

### 3.1 Bounded Analysis Concurrency
- Configured via `MAX_CONCURRENT_IMAGE_ANALYSES = 4` and `MAX_CONCURRENT_VIDEO_ANALYSES = 2`.
- Asynchronous semaphores managed by `ConcurrencyManager`.
- If server capacity is saturated, requests return `429 Too Many Requests` with `ANALYSIS_BUSY` (`retryable: true`).

### 3.2 Execution Timeouts
- `IMAGE_ANALYSIS_TIMEOUT_SECONDS = 45.0`
- `VIDEO_ANALYSIS_TIMEOUT_SECONDS = 180.0`
- Long-running or stuck processing tasks are terminated cleanly via `asyncio.wait_for`, returning `504 Gateway Timeout` with `ANALYSIS_TIMEOUT` (`retryable: false`).

---

## 4. Privacy & Data Protection

### 4.1 Ephemeral Processing & Retention
- Uploaded media and temporary analysis artifacts are managed with configurable retention (`TEMP_FILE_RETENTION_HOURS = 24`).
- `CleanupManager` purges expired artifacts and orphaned temp files.

### 4.2 Sensitive Attribute Handling
- Raw biometric face embeddings and internal model tensors are strictly isolated within backend memory and never exposed in REST API responses or logs.
- Demographic evaluations are labeled strictly as `appearance_based_gender_estimate` and `approximate_age` estimates.
