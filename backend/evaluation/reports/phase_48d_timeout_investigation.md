# Phase 48d Timeout Investigation: Internal Video Analysis Timeout Limit

## Priority 0 Findings

### Exact File Paths and Line Numbers
1. **Setting Definition:**
   - **File:** `backend/app/core/config.py`
   - **Line 47:**
     ```python
     VIDEO_ANALYSIS_TIMEOUT_SECONDS: float = 180.0
     ```

2. **Route Enforcement (`asyncio.wait_for`):**
   - **File:** `backend/app/api/routes.py`
   - **Line 315:**
     ```python
     timeout=settings.VIDEO_ANALYSIS_TIMEOUT_SECONDS
     ```

3. **Log & Exception Throwing:**
   - **File:** `backend/app/api/routes.py`
   - **Line 319:**
     ```python
     logger.error(f"Video analysis timed out for '{file.filename}' after {settings.VIDEO_ANALYSIS_TIMEOUT_SECONDS}s")
     ```
   - **Line 320:**
     ```python
     raise AnalysisTimeoutError(f"Video analysis exceeded maximum duration of {settings.VIDEO_ANALYSIS_TIMEOUT_SECONDS}s.")
     ```

4. **Exception Handling & Response Status:**
   - **File:** `backend/app/api/errors.py`
   - **Line 87–94:**
     `analysis_timeout_exception_handler` translates `AnalysisTimeoutError` to HTTP 504 Gateway Timeout with structured code `"ANALYSIS_TIMEOUT"`.

### Mechanism of the Failure
When a 43-second video (~6.43 MB) is uploaded, the video forensic pipeline samples up to 20 frames. Because each frame undergoes YOLO object detection, InsightFace Buffalo_L demographic extraction, UnivFD synthetic probe, and TruFor dense heatmap localization on CPU (~12–15 seconds per frame), total runtime reaches ~240–300 seconds. While the transport layer keep-alive was raised to 600s in Phase 48c, the internal application-level `asyncio.wait_for` timeout tripped at 180.0s, raising `AnalysisTimeoutError`.
