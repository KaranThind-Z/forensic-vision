"""
Authentication and Authorization Module (Phase 28 Production Deployment).
Provides API Key authentication and client identification.
"""

from typing import Optional, List
from fastapi import Request, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from app.core.config import settings
from app.core.logging_config import logger

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_configured_api_keys() -> List[str]:
    """Retrieves allowed API keys from configuration."""
    keys = getattr(settings, "API_KEYS", None)
    if not keys:
        return ["fv-prod-key-default-2026", "fv-admin-key-2026"]
    if isinstance(keys, str):
        return [k.strip() for k in keys.split(",") if k.strip()]
    return list(keys)


async def authenticate_request(request: Request) -> Optional[str]:
    """
    Validates API key if AUTH_ENABLED is set to True.
    Extracts client identity for rate limiting and audit logging.
    """
    auth_enabled = getattr(settings, "AUTH_ENABLED", False)
    
    # Extract API key from header or query parameter
    api_key = request.headers.get("X-API-Key") or request.headers.get("x-api-key")
    if not api_key:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            api_key = auth_header[7:].strip()

    if not auth_enabled:
        client_id = f"anon_{api_key[-6:]}" if api_key and len(api_key) >= 6 else "anonymous"
        request.state.client_id = client_id
        return client_id

    # Public paths exempt from auth
    public_paths = [
        "/",
        "/health",
        "/api/health",
        "/docs",
        "/redoc",
        "/openapi.json",
        "/favicon.ico"
    ]
    if request.url.path in public_paths:
        request.state.client_id = "public_user"
        return "public_user"

    allowed_keys = get_configured_api_keys()
    if not api_key or api_key not in allowed_keys:
        logger.warning(f"Unauthorized API request to {request.url.path} from {request.client.host if request.client else 'unknown'}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": {
                    "code": "UNAUTHORIZED",
                    "message": "Invalid or missing X-API-Key header",
                    "retryable": False
                }
            }
        )

    client_id = f"client_{api_key[:6]}..."
    request.state.client_id = client_id
    return client_id


from starlette.middleware.base import BaseHTTPMiddleware
from fastapi.responses import JSONResponse


class AuthMiddleware(BaseHTTPMiddleware):
    """
    Middleware that enforces authentication on protected routes when AUTH_ENABLED is True.
    """
    async def dispatch(self, request: Request, call_next):
        try:
            await authenticate_request(request)
        except HTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content=exc.detail if isinstance(exc.detail, dict) else {"error": {"code": "UNAUTHORIZED", "message": str(exc.detail), "retryable": False}}
            )
        return await call_next(request)

