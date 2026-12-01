import os
import sys
import json
import time
import asyncio
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.core.config import settings
from app.core.logging_config import logger
from app.schemas.monitoring import (
    RollingMetricsResponse,
    ScoreDistribution,
    VerdictDistribution,
    LatencyDistribution
)


class RollingMetricsAggregator:
    """
    Computes rolling operational metrics and health statistics across inference logs.
    """
    _instance: Optional["RollingMetricsAggregator"] = None

    @classmethod
    def get_instance(cls) -> "RollingMetricsAggregator":
        if cls._instance is None:
            cls._instance = RollingMetricsAggregator()
        return cls._instance

    def __init__(
        self,
        logs_dir: Optional[Path] = None,
        metrics_dir: Optional[Path] = None
    ):
        self.logs_dir = logs_dir or settings.MONITORING_LOGS_DIR
        self.metrics_dir = metrics_dir or settings.MONITORING_METRICS_DIR
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self._cached_metrics: Dict[str, RollingMetricsResponse] = {}
        self._last_computed: Dict[str, float] = {}

    def load_events_in_window(self, window_hours: int = 24) -> List[Dict[str, Any]]:
        """
        Reads all daily JSONL logs covering the requested window and filters events.
        """
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(hours=window_hours)
        days_to_check = int(np.ceil(window_hours / 24.0)) + 1

        events: List[Dict[str, Any]] = []
        for d in range(days_to_check):
            dt = now - timedelta(days=d)
            date_str = dt.strftime("%Y-%m-%d")
            log_file = self.logs_dir / f"inference_{date_str}.jsonl"
            if log_file.exists():
                try:
                    with open(log_file, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                record = json.loads(line)
                                ts_str = record.get("timestamp_utc")
                                if ts_str:
                                    rec_dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                                    if rec_dt >= cutoff:
                                        events.append(record)
                                else:
                                    events.append(record)
                            except Exception:
                                continue
                except Exception as e:
                    logger.error(f"[RollingMetrics] Error reading log file {log_file}: {e}")

        return events

    def compute_metrics_from_events(
        self,
        events: List[Dict[str, Any]],
        window: str = "24h",
        prior_baseline_events: Optional[List[Dict[str, Any]]] = None
    ) -> RollingMetricsResponse:
        """
        Computes score, verdict, and latency distributions directly from an in-memory event list.
        """
        n = len(events)
        if n == 0:
            # Default empty distribution
            return RollingMetricsResponse(
                window=window,
                sample_count=0,
                score_distribution=ScoreDistribution(
                    mean=0.5, std=0.0, p10=0.5, p50=0.5, p90=0.5, p99=0.5
                ),
                verdict_distribution=VerdictDistribution(
                    likely_manipulated_pct=0.0,
                    likely_authentic_pct=0.0,
                    indeterminate_pct=0.0,
                    unscannable_pct=0.0
                ),
                latency_distribution=LatencyDistribution(
                    p50_total_ms=0.0,
                    p95_total_ms=0.0,
                    p99_total_ms=0.0,
                    per_detector_p95_ms={},
                    per_media_type_p95_ms={}
                ),
                error_rate=0.0,
                detection_rate_stability_delta=0.0,
                status="HEALTHY"
            )

        # 1. Score distribution
        scores = [float(e.get("final_score", 0.5)) for e in events]
        score_arr = np.array(scores, dtype=float)
        score_dist = ScoreDistribution(
            mean=round(float(np.mean(score_arr)), 4),
            std=round(float(np.std(score_arr)), 4),
            p10=round(float(np.percentile(score_arr, 10)), 4),
            p50=round(float(np.percentile(score_arr, 50)), 4),
            p90=round(float(np.percentile(score_arr, 90)), 4),
            p99=round(float(np.percentile(score_arr, 99)), 4)
        )

        # 2. Verdict distribution
        verdicts = [str(e.get("final_verdict", "INDETERMINATE")) for e in events]
        manip_count = sum(1 for v in verdicts if "MANIPULATED" in v or "AI_GENERATED" in v or "FAKE" in v)
        auth_count = sum(1 for v in verdicts if "AUTHENTIC" in v or "REAL" in v)
        unscannable_count = sum(1 for v in verdicts if "UNSCANNABLE" in v)
        indet_count = n - (manip_count + auth_count + unscannable_count)

        manip_pct = round(manip_count / n, 4)
        verdict_dist = VerdictDistribution(
            likely_manipulated_pct=manip_pct,
            likely_authentic_pct=round(auth_count / n, 4),
            indeterminate_pct=round(max(0, indet_count) / n, 4),
            unscannable_pct=round(unscannable_count / n, 4)
        )

        # 3. Latency distribution
        total_latencies = []
        image_latencies = []
        video_latencies = []
        detector_lats: Dict[str, List[float]] = {}

        for e in events:
            l_dict = e.get("latency_ms", {})
            tot = l_dict.get("total")
            if tot is not None:
                total_latencies.append(float(tot))
                m_type = e.get("media_type", "image")
                if m_type == "video":
                    video_latencies.append(float(tot))
                else:
                    image_latencies.append(float(tot))

            for k, val in l_dict.items():
                if k != "total" and val is not None:
                    detector_lats.setdefault(k, []).append(float(val))

        tot_arr = np.array(total_latencies, dtype=float) if total_latencies else np.array([0.0])
        per_det_p95 = {
            k: round(float(np.percentile(np.array(v), 95)), 2)
            for k, v in detector_lats.items() if len(v) > 0
        }
        per_media_p95 = {}
        if image_latencies:
            per_media_p95["image"] = round(float(np.percentile(np.array(image_latencies), 95)), 2)
        if video_latencies:
            per_media_p95["video"] = round(float(np.percentile(np.array(video_latencies), 95)), 2)

        lat_dist = LatencyDistribution(
            p50_total_ms=round(float(np.percentile(tot_arr, 50)), 2),
            p95_total_ms=round(float(np.percentile(tot_arr, 95)), 2),
            p99_total_ms=round(float(np.percentile(tot_arr, 99)), 2),
            per_detector_p95_ms=per_det_p95,
            per_media_type_p95_ms=per_media_p95
        )

        # 4. Error rate
        error_count = sum(1 for e in events if len(e.get("errors", [])) > 0)
        error_rate = round(error_count / n, 4)

        # 5. Detection rate stability delta vs baseline
        if prior_baseline_events and len(prior_baseline_events) > 0:
            base_manip = sum(
                1 for e in prior_baseline_events
                if "MANIPULATED" in str(e.get("final_verdict", "")) or "AI_GENERATED" in str(e.get("final_verdict", ""))
            )
            base_pct = base_manip / len(prior_baseline_events)
            stability_delta = round(abs(manip_pct - base_pct), 4)
        else:
            stability_delta = 0.0

        status = "HEALTHY"
        if error_rate > settings.ALERT_ERROR_RATE_THRESHOLD or lat_dist.p95_total_ms > (settings.ALERT_LATENCY_P95_THRESHOLD_SEC * 1000):
            status = "DEGRADED"

        return RollingMetricsResponse(
            window=window,
            sample_count=n,
            score_distribution=score_dist,
            verdict_distribution=verdict_dist,
            latency_distribution=lat_dist,
            error_rate=error_rate,
            detection_rate_stability_delta=stability_delta,
            status=status
        )

    def get_rolling_metrics(self, window: str = "24h") -> RollingMetricsResponse:
        """
        Returns rolling metrics for the specified window ('24h', '7d', '30d').
        Uses 60-second caching for high performance.
        """
        hours_map = {"24h": 24, "7d": 168, "30d": 720}
        window_hours = hours_map.get(window, 24)
        
        now_ts = time.time()
        if window in self._cached_metrics and (now_ts - self._last_computed.get(window, 0)) < 60:
            return self._cached_metrics[window]

        current_events = self.load_events_in_window(window_hours=window_hours)
        baseline_events = self.load_events_in_window(window_hours=168) if window == "24h" else None

        metrics = self.compute_metrics_from_events(
            events=current_events,
            window=window,
            prior_baseline_events=baseline_events
        )

        self._cached_metrics[window] = metrics
        self._last_computed[window] = now_ts

        # Persist 24h metrics snapshot
        if window == "24h":
            self.persist_metrics(metrics)

        return metrics

    def persist_metrics(self, metrics: RollingMetricsResponse):
        """Saves daily rolling metrics snapshot to disk."""
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        metrics_file = self.metrics_dir / f"rolling_metrics_{date_str}.json"
        try:
            with open(metrics_file, "w", encoding="utf-8") as f:
                f.write(metrics.model_dump_json(indent=2))
        except Exception as e:
            logger.error(f"[RollingMetrics] Error persisting metrics to {metrics_file}: {e}")
