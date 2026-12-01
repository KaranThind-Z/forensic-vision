# Running the Forensic Vision Backend

This document describes the verified, production-grade launch command for the Forensic Vision API backend.

## Recommended Launch Command

To support long-running forensic inference (especially high-resolution videos that sample up to 20 frames across YOLO, InsightFace Buffalo_L, and TruFor models), Uvicorn must be launched with elevated transport timeouts:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --timeout-keep-alive 600 --timeout-graceful-shutdown 60
```

### Parameter Rationale

- `--host 127.0.0.1`: Binds to local loopback interface.
- `--port 8000`: Standard API port for Forensic Vision backend.
- `--timeout-keep-alive 600`: Keeps HTTP persistent connections alive for up to 10 minutes (600 seconds) without packet drops during intensive model inference.
- `--timeout-graceful-shutdown 60`: Grants worker threads up to 60 seconds to finish in-flight frames during server shutdown.

---

## PowerShell Launch Instructions (Windows)

```powershell
# Navigate to backend directory
cd backend

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Launch production server with elevated keep-alive
uvicorn app.main:app --host 127.0.0.1 --port 8000 --timeout-keep-alive 600 --timeout-graceful-shutdown 60
```

### Development Mode (with Live Reload)

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --timeout-keep-alive 600 --timeout-graceful-shutdown 60 --reload
```

---

## Fast Mode for Faster Video Processing

To reduce video processing time by ~60% on CPU (sampling 8 frames instead of 20):

```powershell
$env:VIDEO_FAST_MODE="true"
uvicorn app.main:app --host 127.0.0.1 --port 8000 --timeout-keep-alive 600 --timeout-graceful-shutdown 60
```

---

## Verification

Once running, verify backend readiness:
- Liveness check (immediate, zero model load): [http://127.0.0.1:8000/api/health/live](http://127.0.0.1:8000/api/health/live)
- Full health check: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)
- Interactive API Docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
