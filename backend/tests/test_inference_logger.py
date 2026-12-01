import json
import time
import asyncio
import tempfile
import pytest
from pathlib import Path

from app.monitoring.inference_logger import InferenceLogger
from app.schemas.monitoring import InferenceLogEvent


@pytest.mark.asyncio
async def test_inference_logger_non_blocking_latency():
    """Verify that logging an inference event is non-blocking and executes in < 5ms."""
    with tempfile.TemporaryDirectory() as tmpdir:
        logger_inst = InferenceLogger(logs_dir=Path(tmpdir), maxsize=5000)
        
        sample_event = {
            "analysis_id": "test_perf_id",
            "media_type": "image",
            "file_sha256": "0" * 64,
            "file_size_bytes": 1048576,
            "final_score": 0.85,
            "final_verdict": "LIKELY_MANIPULATED",
            "confidence": 0.85,
            "detector_scores": {"cal_xception": 0.85},
            "latency_ms": {"total": 500}
        }
        
        t0 = time.perf_counter()
        success = logger_inst.log_inference(sample_event)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        
        assert success is True
        assert elapsed_ms < 5.0, f"Logging took {elapsed_ms:.3f}ms (must be < 5ms)"


@pytest.mark.asyncio
async def test_inference_logger_bounded_queue_and_drop():
    """Verify that queue overflow is bounded, drops oldest, increments counter, and does not crash."""
    with tempfile.TemporaryDirectory() as tmpdir:
        small_maxsize = 50
        logger_inst = InferenceLogger(logs_dir=Path(tmpdir), maxsize=small_maxsize)

        # Emit 200 events into maxsize=50 queue
        for i in range(200):
            logger_inst.log_inference({
                "analysis_id": f"event_{i}",
                "media_type": "image",
                "file_sha256": "abc",
                "file_size_bytes": 100,
                "final_score": 0.5,
                "final_verdict": "INDETERMINATE",
                "confidence": 0.5
            })

        stats = logger_inst.get_stats()
        assert stats["queue_size"] <= small_maxsize
        assert stats["total_dropped"] > 0
        assert stats["total_logged"] == 200


@pytest.mark.asyncio
async def test_inference_logger_jsonl_flush_format():
    """Verify that flushed logs write valid JSONL format parseable by schema."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_dir = Path(tmpdir)
        logger_inst = InferenceLogger(logs_dir=log_dir, maxsize=100)

        for i in range(10):
            logger_inst.log_inference({
                "analysis_id": f"id_{i}",
                "media_type": "image",
                "file_sha256": "a" * 64,
                "file_size_bytes": 1000 + i,
                "final_score": 0.1 * i,
                "final_verdict": "LIKELY_AUTHENTIC" if i < 5 else "LIKELY_MANIPULATED",
                "confidence": 0.9,
                "detector_scores": {"cal_xception": 0.1 * i},
                "latency_ms": {"total": 100 + i * 10}
            })

        flushed = await logger_inst.flush()
        assert flushed == 10

        log_files = list(log_dir.glob("inference_*.jsonl"))
        assert len(log_files) > 0

        total_parsed = 0
        for lf in log_files:
            with open(lf, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    event_obj = InferenceLogEvent(**data)
                    assert len(event_obj.file_sha256) == 64
                    total_parsed += 1

        assert total_parsed == 10
