import os
import sys
import json
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.core.logging_config import logger
from app.schemas.monitoring import FeedbackRequest, FeedbackEvent


class FeedbackCollector:
    """
    Manages optional human-in-the-loop and user verification feedback.
    Computes rolling empirical accuracy when sufficient feedback samples (>50) exist.
    """
    _instance: Optional["FeedbackCollector"] = None

    @classmethod
    def get_instance(cls) -> "FeedbackCollector":
        if cls._instance is None:
            cls._instance = FeedbackCollector()
        return cls._instance

    def __init__(self, feedback_dir: Optional[Path] = None):
        self.feedback_dir = feedback_dir or settings.MONITORING_FEEDBACK_DIR
        self.feedback_dir.mkdir(parents=True, exist_ok=True)
        self.feedback_file = self.feedback_dir / "feedback.jsonl"

    def record_feedback(self, req: FeedbackRequest) -> FeedbackEvent:
        """Records a user verification event to disk."""
        event = FeedbackEvent(
            feedback_id=str(uuid.uuid4())[:12],
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            analysis_id=req.analysis_id,
            user_label=req.user_label,
            corrected_verdict=req.corrected_verdict,
            comments=req.comments
        )

        try:
            with open(self.feedback_file, "a", encoding="utf-8") as f:
                f.write(event.model_dump_json() + "\n")
            logger.info(f"[FeedbackCollector] Recorded feedback for analysis {req.analysis_id}: {req.user_label}")
        except Exception as e:
            logger.error(f"[FeedbackCollector] Error saving feedback: {e}")

        return event

    def get_feedback_stats(self, window_days: int = 7) -> Dict[str, Any]:
        """
        Computes feedback statistics over the window.
        Returns accuracy only when sample count > 50 (strictly no synthesis).
        """
        if not self.feedback_file.exists():
            return {"sample_count": 0, "accuracy": None, "flag_regression": False}

        cutoff = datetime.now(timezone.utc) - timedelta(days=window_days)
        events: List[Dict[str, Any]] = []

        try:
            with open(self.feedback_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        ts_str = record.get("timestamp_utc")
                        if ts_str:
                            dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                            if dt >= cutoff:
                                events.append(record)
                    except Exception:
                        continue
        except Exception as e:
            logger.error(f"[FeedbackCollector] Error reading feedback: {e}")
            return {"sample_count": 0, "accuracy": None, "flag_regression": False}

        n = len(events)
        if n < 50:
            return {
                "sample_count": n,
                "accuracy": None,
                "flag_regression": False,
                "note": f"Sample count ({n}) below statistical confidence threshold (N >= 50). Rolling accuracy not computed."
            }

        correct_count = sum(1 for e in events if e.get("user_label") == "correct")
        accuracy = round(correct_count / n, 4)

        # Compare against baseline ~0.8981 (flag if drop > 5 points, i.e. < 0.8481)
        flag_reg = bool(accuracy < 0.8481)

        return {
            "sample_count": n,
            "correct_count": correct_count,
            "accuracy": accuracy,
            "flag_regression": flag_reg
        }
