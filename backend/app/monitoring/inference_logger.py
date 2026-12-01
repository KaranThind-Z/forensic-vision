import os
import sys
import json
import time
import asyncio
import hashlib
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from app.core.config import settings
from app.core.logging_config import logger
from app.schemas.monitoring import InferenceLogEvent


class InferenceLogger:
    """
    Non-blocking, asynchronous inference logger with bounded in-memory queue.
    Flushes events in batches to daily rotated JSON Lines files.
    """
    _instance: Optional["InferenceLogger"] = None

    @classmethod
    def get_instance(cls) -> "InferenceLogger":
        if cls._instance is None:
            cls._instance = InferenceLogger()
        return cls._instance

    def __init__(
        self,
        logs_dir: Optional[Path] = None,
        maxsize: Optional[int] = None,
        flush_interval: Optional[float] = None
    ):
        self.logs_dir = logs_dir or settings.MONITORING_LOGS_DIR
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.maxsize = maxsize or settings.MONITORING_QUEUE_MAXSIZE
        self.flush_interval = flush_interval or settings.MONITORING_FLUSH_INTERVAL_SECONDS
        
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=self.maxsize)
        self._flush_task: Optional[asyncio.Task] = None
        self._running: bool = False
        
        # Internal counters
        self.total_logged: int = 0
        self.total_dropped: int = 0
        self.total_flushed: int = 0

    @staticmethod
    def compute_sha256(data: bytes) -> str:
        """Computes SHA-256 digest of media byte stream without storing raw media."""
        if not data:
            return "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        return hashlib.sha256(data).hexdigest()

    def start(self):
        """Starts the background disk writer task if not already running."""
        if not self._running:
            self._running = True
            try:
                loop = asyncio.get_running_loop()
                self._flush_task = loop.create_task(self._background_flush_loop())
                logger.info("[InferenceLogger] Background async flush worker started.")
            except RuntimeError:
                # No active event loop yet (e.g. at import/test time)
                pass

    async def stop(self):
        """Stops background worker and drains remaining items."""
        self._running = False
        if self._flush_task and not self._flush_task.done():
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass
        await self.flush()
        logger.info("[InferenceLogger] Stopped and drained.")

    def log_inference(self, event: Union[InferenceLogEvent, Dict[str, Any]]) -> bool:
        """
        Non-blocking enqueue of an inference event.
        Guarantees <1ms overhead for the request thread.
        If queue is full, drops the oldest event to protect server memory.
        """
        if isinstance(event, dict):
            event_dict = event
        else:
            event_dict = event.model_dump()

        # Ensure timestamp
        if "timestamp_utc" not in event_dict:
            event_dict["timestamp_utc"] = datetime.now(timezone.utc).isoformat()

        try:
            self.queue.put_nowait(event_dict)
            self.total_logged += 1
            return True
        except asyncio.QueueFull:
            # Drop oldest item
            try:
                _ = self.queue.get_nowait()
                self.queue.task_done()
                self.total_dropped += 1
                logger.warning(
                    f"[InferenceLogger] Queue full (maxsize={self.maxsize}). Dropped oldest event. "
                    f"Total dropped so far: {self.total_dropped}"
                )
            except asyncio.QueueEmpty:
                pass
            
            # Retry put
            try:
                self.queue.put_nowait(event_dict)
                self.total_logged += 1
                return True
            except asyncio.QueueFull:
                self.total_dropped += 1
                return False

    async def _background_flush_loop(self):
        """Periodically flushes queued events to disk and performs daily log cleanup."""
        last_cleanup = time.time()
        while self._running:
            try:
                await asyncio.sleep(self.flush_interval)
                await self.flush()

                # Run cleanup every 24 hours
                if time.time() - last_cleanup > 86400:
                    self.cleanup_expired_logs(settings.MONITORING_RETENTION_DAYS)
                    last_cleanup = time.time()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[InferenceLogger] Error in flush loop: {e}")

    async def flush(self) -> int:
        """Flushes all currently buffered events in the queue to disk."""
        items: List[Dict[str, Any]] = []
        while not self.queue.empty():
            try:
                item = self.queue.get_nowait()
                items.append(item)
                self.queue.task_done()
            except asyncio.QueueEmpty:
                break

        if not items:
            return 0

        # Group items by date for proper daily rotation
        grouped: Dict[str, List[str]] = {}
        for it in items:
            ts_str = it.get("timestamp_utc", datetime.now(timezone.utc).isoformat())
            try:
                dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                date_str = dt.strftime("%Y-%m-%d")
            except Exception:
                date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

            line = json.dumps(it)
            grouped.setdefault(date_str, []).append(line)

        # Write to respective daily jsonl files
        written_count = 0
        for date_str, lines in grouped.items():
            log_path = self.logs_dir / f"inference_{date_str}.jsonl"
            try:
                with open(log_path, "a", encoding="utf-8") as f:
                    for line in lines:
                        f.write(line + "\n")
                written_count += len(lines)
            except Exception as e:
                logger.error(f"[InferenceLogger] Failed writing to {log_path}: {e}")

        self.total_flushed += written_count
        return written_count

    def cleanup_expired_logs(self, retention_days: int = 30) -> int:
        """Removes inference log files older than retention_days."""
        now = datetime.now(timezone.utc)
        cutoff_date = now - timedelta(days=retention_days)
        deleted_count = 0

        for file_path in self.logs_dir.glob("inference_*.jsonl"):
            try:
                date_part = file_path.stem.replace("inference_", "")
                file_date = datetime.strptime(date_part, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                if file_date < cutoff_date:
                    file_path.unlink()
                    deleted_count += 1
                    logger.info(f"[InferenceLogger] Cleaned up expired log: {file_path.name}")
            except Exception as e:
                logger.warning(f"[InferenceLogger] Error inspecting log {file_path}: {e}")

        return deleted_count

    def get_stats(self) -> Dict[str, Any]:
        """Returns runtime monitoring telemetry stats."""
        return {
            "queue_size": self.queue.qsize(),
            "maxsize": self.maxsize,
            "total_logged": self.total_logged,
            "total_dropped": self.total_dropped,
            "total_flushed": self.total_flushed,
            "is_running": self._running,
            "logs_dir": str(self.logs_dir)
        }
