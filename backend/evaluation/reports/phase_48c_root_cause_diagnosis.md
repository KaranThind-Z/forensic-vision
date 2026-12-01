# Phase 48c Root Cause Diagnosis: Video Processing Transport-Layer Timeout

## Summary
- **Issue:** Forensic Vision backend reliably handles small videos (<2MB) but disconnects on large videos (~40MB).
- **Behavior:** The failure is time-dependent rather than payload-size-dependent. Small videos process in <30 seconds, while large videos (sampling up to 20 frames with TruFor + InsightFace + UnivFD) take 4 to 8 minutes on CPU (~80-90 seconds per frame). During execution, the client connection drops prematurely.

## Current Configuration Audit
1. **Existing Launch Commands:**
   - `README.md` (Line 79): `uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload`
   - `FINAL_HANDOFF.md` (Line 111): `uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload`
   - `docs/deployment.md` (Line 60): `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1`
   - `backend/app/main.py` (Line 111): `uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.APP_DEBUG)`

2. **Default Parameter Inspection:**
   - `--timeout-keep-alive`: **5 seconds** (Uvicorn default when unconfigured)
   - `--timeout-graceful-shutdown`: **30 seconds** (Uvicorn default when unconfigured)

## Root Cause Mechanism
1. **Transport Socket Starvation:**
   With `--timeout-keep-alive 5`, any HTTP/1.1 persistent TCP socket that experiences an idle or unacknowledged communication interval exceeding 5 seconds is subject to closure.
2. **Asyncio Event Loop Blocking:**
   In `backend/app/api/routes.py`, `@router.post("/analyze/video")` is declared as `async def analyze_video(file: UploadFile)`. However, `VideoService.process_video_upload()` executes synchronous, CPU-intensive video frame decoding, YOLO inference, InsightFace Buffalo_L feature extraction, and TruFor neural network passes directly on the main event loop thread without yielding or delegating to a worker thread pool.
3. **Compound Failure:**
   While the event loop thread is frozen in heavy CPU matrix multiplications for 4-8 minutes, Uvicorn cannot process socket heartbeats, accept liveness probes, or process TCP window updates. The client or intermediary proxy times out, resulting in a broken pipe or connection drop.

## Remediation Plan
1. **Priority 1:** Update Uvicorn launch command with `--timeout-keep-alive 600 --timeout-graceful-shutdown 60`. Document in `backend/RUN_BACKEND.md`, `README.md`, and `FINAL_HANDOFF.md`.
2. **Priority 2:** Offload CPU-heavy inference from the event loop in `backend/app/api/routes.py` using `await asyncio.to_thread(...)`.
3. **Priority 3:** Add an `AbortController` with a 15-minute timeout (900,000 ms) in `frontend/src/services/api.ts` with friendly user messaging.
4. **Priority 4:** Add periodic progress logging (`[video] Processed frame X/N, elapsed Ys`) in `backend/app/analyzers/video_analyzer.py`.
5. **Priority 5:** Add `VIDEO_FAST_MODE = False` configuration flag (sampling 8 frames instead of 20 when enabled) and log state on startup.
6. **Priority 6:** Add dedicated immediate `/api/health/live` liveness endpoint.
