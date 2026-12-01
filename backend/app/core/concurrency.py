import asyncio
from typing import Optional
from contextlib import asynccontextmanager

from app.core.config import settings
from app.core.logging_config import logger


class AnalysisBusyError(Exception):
    """Raised when analysis concurrency capacity is saturated."""
    def __init__(self, message: str = "System is currently busy processing other analyses. Please retry shortly.", retryable: bool = True):
        self.message = message
        self.retryable = retryable
        super().__init__(self.message)


class AnalysisTimeoutError(Exception):
    """Raised when an analysis operation exceeds its configured maximum execution time."""
    def __init__(self, message: str = "Analysis exceeded maximum allowed execution time.", retryable: bool = False):
        self.message = message
        self.retryable = retryable
        super().__init__(self.message)


class ConcurrencyManager:
    """
    Manages bounded concurrency semaphores to protect server CPU/GPU/RAM from exhaustion.
    """
    _image_semaphore: Optional[asyncio.Semaphore] = None
    _video_semaphore: Optional[asyncio.Semaphore] = None

    @classmethod
    def get_image_semaphore(cls) -> asyncio.Semaphore:
        if cls._image_semaphore is None:
            cls._image_semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_IMAGE_ANALYSES)
        return cls._image_semaphore

    @classmethod
    def get_video_semaphore(cls) -> asyncio.Semaphore:
        if cls._video_semaphore is None:
            cls._video_semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_VIDEO_ANALYSES)
        return cls._video_semaphore

    @classmethod
    @asynccontextmanager
    async def acquire_image_slot(cls, timeout: float = 1.0):
        sem = cls.get_image_semaphore()
        acquired = False
        try:
            # Attempt to acquire slot with short wait timeout
            acquired = await asyncio.wait_for(sem.acquire(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Image analysis slot acquisition timed out: server is at capacity.")
            raise AnalysisBusyError("Image analysis capacity is currently saturated. Please retry shortly.")

        try:
            yield
        finally:
            if acquired:
                sem.release()

    @classmethod
    @asynccontextmanager
    async def acquire_video_slot(cls, timeout: float = 2.0):
        sem = cls.get_video_semaphore()
        acquired = False
        try:
            acquired = await asyncio.wait_for(sem.acquire(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Video analysis slot acquisition timed out: server is at capacity.")
            raise AnalysisBusyError("Video analysis capacity is currently saturated. Please retry shortly.")

        try:
            yield
        finally:
            if acquired:
                sem.release()
