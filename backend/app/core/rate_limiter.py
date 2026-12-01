"""
In-memory Token Bucket / Sliding Window Rate Limiter (Phase 28 Production Deployment).
Protects analysis endpoints against high-volume traffic bursts and denial of service.
"""

import time
import threading
from typing import Dict, Tuple, Optional
from fastapi import Request, Response, HTTPException, status
from starlette.middleware.base import BaseHTTPMiddleware
from app.core.config import settings
from app.core.logging_config import logger


class InMemoryRateLimiter:
    """
    Thread-safe in-memory sliding window rate limiter.
    """
    _instance: Optional["InMemoryRateLimiter"] = None
    _lock = threading.Lock()

    def __init__(self):
        # Maps client_identifier -> list of timestamps
        self._history: Dict[str, list] = {}
        self._history_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "InMemoryRateLimiter":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def is_allowed(self, client_id: str, max_requests: int, window_seconds: int) -> Tuple[bool, int, int]:
        """
        Evaluates whether client is within rate limits.
        Returns: (allowed: bool, remaining_requests: int, retry_after_seconds: int)
        """
        now = time.time()
        window_start = now - window_seconds

        with self._history_lock:
            if client_id not in self._history:
                self._history[client_id] = []

            # Prune expired timestamps
            self._history[client_id] = [t for t in self._history[client_id] if t > window_start]
            current_count = len(self._history[client_id])

            if current_count >= max_requests:
                oldest_timestamp = self._history[client_id][0] if self._history[client_id] else window_start
                retry_after = max(1, int(oldest_timestamp + window_seconds - now))
                return False, 0, retry_after

            self._history[client_id].append(now)
            remaining = max_requests - (current_count + 1)
            return True, remaining, 0

    def reset(self):
        """Clears rate limit state (useful for tests)."""
        with self._history_lock:
            self._history.clear()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    FastAPI middleware applying rate limits to API requests.
    """
    async def dispatch(self, request: Request, call_next):
        rate_limit_enabled = getattr(settings, "RATE_LIMIT_ENABLED", True)
        if not rate_limit_enabled:
            return await call_next(request)

        # Skip rate limiting for static docs and basic health endpoints
        path = request.url.path
        if path in ["/", "/health", "/api/health", "/docs", "/redoc", "/openapi.json", "/favicon.ico"]:
            return await call_next(request)

        # Identify client by IP or API Key
        client_ip = request.client.host if request.client else "unknown"
        api_key = request.headers.get("X-API-Key") or ""
        client_id = f"{client_ip}:{api_key[:8]}"

        max_reqs = getattr(settings, "RATE_LIMIT_REQUESTS", 120)
        window_sec = getattr(settings, "RATE_LIMIT_WINDOW_SECONDS", 60)

        limiter = InMemoryRateLimiter.get_instance()
        allowed, remaining, retry_after = limiter.is_allowed(client_id, max_reqs, window_sec)

        if not allowed:
            logger.warning(f"Rate limit exceeded for client {client_id} on {path} (retry after {retry_after}s)")
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "error": {
                        "code": "RATE_LIMIT_EXCEEDED",
                        "message": f"Too many requests. Limit is {max_reqs} requests per {window_sec}s.",
                        "retryable": True,
                        "retry_after_seconds": retry_after
                    }
                },
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(max_reqs),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(int(time.time() + retry_after))
                }
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(max_reqs)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response
