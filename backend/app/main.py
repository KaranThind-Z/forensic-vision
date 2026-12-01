from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.logging_config import logger
from app.api.routes import router as api_router, health_check
from app.api.errors import (
    APIException,
    api_exception_handler,
    media_validation_exception_handler,
    analysis_busy_exception_handler,
    analysis_timeout_exception_handler,
    http_exception_handler,
    unhandled_exception_handler
)
from app.services.validation import MediaValidationError
from app.core.concurrency import AnalysisBusyError, AnalysisTimeoutError
from app.core.cleanup import CleanupManager


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"FORENSIC VISION backend starting up in [{settings.APP_ENV}] mode.")
    logger.info(f"CORS Origins: {settings.CORS_ORIGINS}")
    logger.info(f"Device target: {settings.DEVICE}")
    logger.info(f"[config] Video Fast Mode: {'ENABLED (8 frames)' if getattr(settings, 'VIDEO_FAST_MODE', False) else 'DISABLED (20 frames)'}")
    if settings.AUTO_CLEANUP_TEMP_FILES:
        try:
            CleanupManager.cleanup_expired_files(settings.TEMP_FILE_RETENTION_HOURS)
        except Exception as e:
            logger.warning(f"Startup cleanup encountered error: {e}")
    
    from app.monitoring.inference_logger import InferenceLogger
    InferenceLogger.get_instance().start()
    
    yield
    
    await InferenceLogger.get_instance().stop()
    logger.info("FORENSIC VISION backend shutting down.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="FORENSIC VISION API",
        description="Explainable AI-powered Image and Video Authenticity and Manipulation Analysis System (Phase 7: Production Hardening)",
        version="7.0.0",
        debug=settings.APP_DEBUG,
        lifespan=lifespan
    )

    # Register standardized error handlers
    app.add_exception_handler(APIException, api_exception_handler)
    app.add_exception_handler(MediaValidationError, media_validation_exception_handler)
    app.add_exception_handler(AnalysisBusyError, analysis_busy_exception_handler)
    app.add_exception_handler(AnalysisTimeoutError, analysis_timeout_exception_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
    # Phase 28 Production Middlewares: Audit Logging, Rate Limiting, and Authentication
    from app.core.audit_logger import AuditLoggingMiddleware
    from app.core.rate_limiter import RateLimitMiddleware
    from app.core.auth import AuthMiddleware

    app.add_middleware(AuditLoggingMiddleware)
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(AuthMiddleware)

    # CORS configuration - Added LAST so it wraps as the outermost middleware handling all responses & errors
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS if isinstance(settings.CORS_ORIGINS, list) else ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


    # Include API routes
    app.include_router(api_router)

    @app.get("/", tags=["Root"])
    async def root():
        return {
            "app": "FORENSIC VISION",
            "tagline": "Explainable AI-powered media authenticity and manipulation analysis",
            "version": "7.0.0-phase7",
            "status": "operational",
            "phase": "Phase 7: Production Hardening, Security & End-to-End Validation",
            "endpoints": {
                "health": "/health",
                "api_health": "/api/health",
                "analyze_image": "/api/analyze/image",
                "analyze_video": "/api/analyze/video",
                "results": "/api/results/{filename}",
                "forensic_artifacts": "/api/results/forensic/{analysis_id}/{artifact_name}",
                "docs": "/docs"
            }
        }

    @app.get("/health/live", tags=["Root"])
    async def root_health_live():
        return {"status": "ALIVE", "service": "FORENSIC VISION"}

    @app.get("/health", tags=["Root"])
    async def root_health():
        return await health_check()

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.APP_DEBUG,
        timeout_keep_alive=600,
        timeout_graceful_shutdown=60
    )
