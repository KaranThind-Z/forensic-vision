# Deployment & Operations Guide

## Overview
This document outlines production deployment, environment setup, resource boundaries, startup procedures, and operational monitoring for **Forensic Vision**.

---

## 1. Environment & Prerequisites
- **Python**: 3.10 to 3.13 (64-bit)
- **Node.js**: 18+ and npm
- **C/C++ Build Tools**: Visual C++ Redistributable (Windows) / build-essential (Linux)
- **RAM**: Minimum 8GB recommended (16GB recommended for concurrent video processing)
- **Disk**: ~2GB for model weights and scratch storage

---

## 2. Configuration Setup
Create a `.env` file in `backend/` based on `.env.example`:

```bash
# Server Settings
APP_NAME="Forensic Vision API"
APP_ENV="production"
APP_DEBUG=false
HOST="0.0.0.0"
PORT=8000
CORS_ORIGINS=["http://localhost:5173", "http://127.0.0.1:5173"]

# Hardware Acceleration
DEVICE="auto"  # "auto", "cuda", or "cpu"
ENABLE_ML_ON_STARTUP=true

# Resource Limits
MAX_IMAGE_SIZE_MB=50
MAX_VIDEO_SIZE_MB=500
MAX_IMAGE_PIXELS=50000000
MAX_VIDEO_DURATION_SECONDS=300.0
MAX_VIDEO_FRAMES=15000

# Concurrency & Timeouts
MAX_CONCURRENT_IMAGE_ANALYSES=4
MAX_CONCURRENT_VIDEO_ANALYSES=2
IMAGE_ANALYSIS_TIMEOUT_SECONDS=45.0
VIDEO_ANALYSIS_TIMEOUT_SECONDS=180.0

# Retention & Cleanup
TEMP_FILE_RETENTION_HOURS=24
AUTO_CLEANUP_TEMP_FILES=true
```

---

## 3. Starting the Services

### Backend Service (Uvicorn ASGI)
```bash
cd backend
# Activate virtual environment
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

### Frontend Web Client (Production Build)
```bash
cd frontend
npm install
npm run build
npm run preview -- --port 5173 --host
```

---

## 4. Health Checks & Monitoring
- **Liveness & Diagnostics**: `GET /api/health`
  - Returns `status: "healthy"` when all models and storage targets are operational.
  - Returns `status: "degraded"` when one or more optional models are missing or in error.
  - Returns `status: "unhealthy"` if core services or storage fail.
- **Storage Readiness**: Checks that `uploads/` and `results/` are writable.
