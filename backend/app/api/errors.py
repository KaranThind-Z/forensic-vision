import traceback
from typing import Any, Dict, Optional
from fastapi import Request, HTTPException, status
from fastapi.responses import JSONResponse

from app.core.logging_config import logger
from app.services.validation import MediaValidationError
from app.core.concurrency import AnalysisBusyError, AnalysisTimeoutError


class APIException(Exception):
    """Base exception for application errors with structured error payloads."""
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        analysis_id: Optional[str] = None,
        retryable: bool = False,
        details: Optional[Dict[str, Any]] = None
    ):
        self.code = code
        self.message = message
        self.status_code = status_code
        self.analysis_id = analysis_id
        self.retryable = retryable
        self.details = details
        super().__init__(self.message)


def build_error_response(
    code: str,
    message: str,
    status_code: int,
    analysis_id: Optional[str] = None,
    retryable: bool = False,
    details: Optional[Dict[str, Any]] = None
) -> JSONResponse:
    """Builds a standardized API error JSONResponse with backward compatibility."""
    payload = {
        "error": {
            "code": code,
            "message": message,
            "analysis_id": analysis_id,
            "retryable": retryable,
            "details": details
        },
        "detail": message
    }
    return JSONResponse(status_code=status_code, content=payload)


async def api_exception_handler(request: Request, exc: APIException) -> JSONResponse:
    logger.warning(f"APIException [{exc.code}] on {request.url.path}: {exc.message}")
    return build_error_response(
        code=exc.code,
        message=exc.message,
        status_code=exc.status_code,
        analysis_id=exc.analysis_id,
        retryable=exc.retryable,
        details=exc.details
    )


async def media_validation_exception_handler(request: Request, exc: MediaValidationError) -> JSONResponse:
    logger.warning(f"MediaValidationError [{getattr(exc, 'code', 'INVALID_FILE')}] on {request.url.path}: {exc.message}")
    code = getattr(exc, "code", "INVALID_FILE")
    retryable = getattr(exc, "retryable", False)
    return build_error_response(
        code=code,
        message=exc.message,
        status_code=exc.status_code,
        retryable=retryable
    )


async def analysis_busy_exception_handler(request: Request, exc: AnalysisBusyError) -> JSONResponse:
    logger.warning(f"AnalysisBusy on {request.url.path}: {exc.message}")
    return build_error_response(
        code="ANALYSIS_BUSY",
        message=exc.message,
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        retryable=True
    )


async def analysis_timeout_exception_handler(request: Request, exc: AnalysisTimeoutError) -> JSONResponse:
    logger.error(f"AnalysisTimeout on {request.url.path}: {exc.message}")
    return build_error_response(
        code="ANALYSIS_TIMEOUT",
        message=exc.message,
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        retryable=False
    )


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    code_map = {
        400: "INVALID_FILE",
        404: "NOT_FOUND",
        413: "FILE_TOO_LARGE",
        429: "ANALYSIS_BUSY",
        500: "ANALYSIS_ERROR",
        503: "MODEL_UNAVAILABLE",
        504: "ANALYSIS_TIMEOUT",
    }
    code = code_map.get(exc.status_code, "ANALYSIS_ERROR")
    logger.warning(f"HTTPException [{exc.status_code}] on {request.url.path}: {exc.detail}")
    return build_error_response(
        code=code,
        message=str(exc.detail),
        status_code=exc.status_code,
        retryable=(exc.status_code in [429, 503])
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(f"Unhandled Exception on {request.url.path}: {exc}\n{traceback.format_exc()}")
    return build_error_response(
        code="ANALYSIS_ERROR",
        message="An internal server error occurred during analysis.",
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        retryable=False
    )
