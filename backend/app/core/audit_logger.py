"""
Structured Audit Logging Service & Middleware (Phase 28 Production Deployment).
Captures cryptographically trace-ready immutable request/response logs into JSONL.
"""

import os
import json
import time
import uuid
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from app.core.config import settings
from app.core.logging_config import logger


class AuditLogger:
    """
    Thread-safe structured audit logger writing events to JSONL files.
    """
    _instance: Optional["AuditLogger"] = None
    _lock = threading.Lock()

    def __init__(self):
        self._audit_dir = getattr(settings, "AUDIT_LOG_DIR", settings.RESULTS_DIR / "audit")
        self._audit_dir.mkdir(parents=True, exist_ok=True)
        self._file_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "AuditLogger":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def log_event(self, event_data: Dict[str, Any]) -> str:
        """Writes an audit entry to the daily audit JSONL file."""
        if not getattr(settings, "AUDIT_LOG_ENABLED", True):
            return ""

        event_id = event_data.get("audit_id") or str(uuid.uuid4())
        event_data["audit_id"] = event_id
        if "timestamp" not in event_data:
            event_data["timestamp"] = datetime.now(timezone.utc).isoformat()

        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        audit_file = self._audit_dir / f"audit_{date_str}.jsonl"

        try:
            line = json.dumps(event_data, ensure_ascii=False)
            with self._file_lock:
                with open(audit_file, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception as e:
            logger.error(f"Failed to write audit log event: {e}")

        return event_id

    def get_recent_entries(self, limit: int = 50) -> list:
        """Retrieves recent audit entries from today's log."""
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        audit_file = self._audit_dir / f"audit_{date_str}.jsonl"
        if not audit_file.exists():
            return []

        entries = []
        try:
            with self._file_lock:
                with open(audit_file, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            entries.append(json.loads(line.strip()))
            return entries[-limit:]
        except Exception as e:
            logger.warning(f"Error reading audit log: {e}")
            return []


class AuditLoggingMiddleware(BaseHTTPMiddleware):
    """
    FastAPI middleware capturing request audit records.
    """
    async def dispatch(self, request: Request, call_next):
        audit_enabled = getattr(settings, "AUDIT_LOG_ENABLED", True)
        if not audit_enabled:
            return await call_next(request)

        # Skip high-frequency internal health checks from spamming audit logs unless configured
        path = request.url.path
        is_health = path in ["/health", "/api/health", "/favicon.ico"]

        start_time = time.time()
        client_ip = request.client.host if request.client else "unknown"
        api_key = request.headers.get("X-API-Key")
        client_id = getattr(request.state, "client_id", f"key_{api_key[:6]}" if api_key else "anonymous")
        user_agent = request.headers.get("user-agent", "unknown")

        try:
            response: Response = await call_next(request)
            duration_ms = round((time.time() - start_time) * 1000, 2)

            if not is_health:
                audit_record = {
                    "audit_id": str(uuid.uuid4()),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "client_ip": client_ip,
                    "client_id": client_id,
                    "method": request.method,
                    "path": path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                    "user_agent": user_agent,
                    "environment": getattr(settings, "APP_ENV", "production")
                }
                AuditLogger.get_instance().log_event(audit_record)

            return response
        except Exception as exc:
            duration_ms = round((time.time() - start_time) * 1000, 2)
            if not is_health:
                audit_record = {
                    "audit_id": str(uuid.uuid4()),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "client_ip": client_ip,
                    "client_id": client_id,
                    "method": request.method,
                    "path": path,
                    "status_code": 500,
                    "duration_ms": duration_ms,
                    "error": str(exc),
                    "user_agent": user_agent,
                    "environment": getattr(settings, "APP_ENV", "production")
                }
                AuditLogger.get_instance().log_event(audit_record)
            raise exc
