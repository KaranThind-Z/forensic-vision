import os
import sys
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import settings
from app.core.logging_config import logger
from app.schemas.monitoring import (
    AlertEvent,
    RollingMetricsResponse,
    DriftReportResponse
)


class AlertManager:
    """
    Evaluates operational metrics and drift reports against configurable thresholds,
    generates alert events, and persists them to an append-only JSONL log.
    """
    _instance: Optional["AlertManager"] = None

    @classmethod
    def get_instance(cls) -> "AlertManager":
        if cls._instance is None:
            cls._instance = AlertManager()
        return cls._instance

    def __init__(self, alerts_dir: Optional[Path] = None):
        self.alerts_dir = alerts_dir or settings.MONITORING_ALERTS_DIR
        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        self.alerts_file = self.alerts_dir / "alerts.jsonl"
        self._active_alerts: List[AlertEvent] = []

    def evaluate_rules(
        self,
        metrics: Optional[RollingMetricsResponse] = None,
        drift: Optional[DriftReportResponse] = None
    ) -> List[AlertEvent]:
        """
        Evaluates active thresholds against current operational state and triggers alerts.
        """
        new_alerts: List[AlertEvent] = []
        now_iso = datetime.now(timezone.utc).isoformat()

        # Rule 1: Latency SLA Breach
        if metrics and metrics.sample_count > 0:
            p95_ms = metrics.latency_distribution.p95_total_ms
            threshold_ms = settings.ALERT_LATENCY_P95_THRESHOLD_SEC * 1000.0
            if p95_ms > threshold_ms:
                sev = "CRITICAL" if p95_ms > (threshold_ms * 1.5) else "WARNING"
                alert = AlertEvent(
                    alert_id=str(uuid.uuid4())[:12],
                    timestamp_utc=now_iso,
                    severity=sev,
                    alert_type="LATENCY_BREACH",
                    details={
                        "observed_p95_ms": p95_ms,
                        "threshold_p95_ms": threshold_ms,
                        "window": metrics.window
                    },
                    recommended_action="Inspect CPU/GPU queuing and verify TruFor downscaling pre-scaling pipeline."
                )
                new_alerts.append(alert)

            # Rule 2: Error Rate Threshold
            if metrics.error_rate > settings.ALERT_ERROR_RATE_THRESHOLD:
                sev = "CRITICAL" if metrics.error_rate > (settings.ALERT_ERROR_RATE_THRESHOLD * 2.5) else "WARNING"
                alert = AlertEvent(
                    alert_id=str(uuid.uuid4())[:12],
                    timestamp_utc=now_iso,
                    severity=sev,
                    alert_type="ERROR_RATE",
                    details={
                        "observed_error_rate": metrics.error_rate,
                        "threshold": settings.ALERT_ERROR_RATE_THRESHOLD,
                        "sample_count": metrics.sample_count
                    },
                    recommended_action="Review server error logs and inspect recent payload formats."
                )
                new_alerts.append(alert)

            # Rule 3: Detection Rate Shift
            if metrics.detection_rate_stability_delta > 0.15:
                alert = AlertEvent(
                    alert_id=str(uuid.uuid4())[:12],
                    timestamp_utc=now_iso,
                    severity="WARNING",
                    alert_type="DETECTION_RATE_SHIFT",
                    details={
                        "detection_rate_delta": metrics.detection_rate_stability_delta,
                        "current_manipulated_pct": metrics.verdict_distribution.likely_manipulated_pct
                    },
                    recommended_action="Validate input traffic source distributions for emerging deepfake generator shifts."
                )
                new_alerts.append(alert)

        # Rule 4: Statistical Output Score Drift (PSI / KS)
        if drift and drift.overall_drift_detected:
            sev = "CRITICAL" if drift.verdict == "CRITICAL_DRIFT" else "WARNING"
            alert = AlertEvent(
                alert_id=str(uuid.uuid4())[:12],
                timestamp_utc=now_iso,
                severity=sev,
                alert_type="SCORE_DRIFT",
                details={
                    "psi_value": drift.score_psi.psi_value,
                    "psi_verdict": drift.score_psi.verdict,
                    "ks_d_statistic": drift.score_ks.d_statistic,
                    "ks_p_value": drift.score_ks.p_value,
                    "verdict": drift.verdict
                },
                recommended_action=drift.recommended_action
            )
            new_alerts.append(alert)

        # Persist triggered alerts
        for alert in new_alerts:
            self._active_alerts.append(alert)
            self._persist_alert(alert)

        return new_alerts

    def evaluate_ood_alert(
        self,
        ood_score: float,
        fused_score: float,
        sample_id: Optional[str] = None
    ) -> Optional[AlertEvent]:
        """
        Phase 27 OOD Alert: Fires when OOD adapter score > 0.70 AND fused score < 0.50.
        """
        if ood_score >= getattr(settings, "ALERT_OOD_PROBE_THRESHOLD", 0.70) and fused_score <= getattr(settings, "ALERT_OOD_FUSED_THRESHOLD", 0.50):
            now_iso = datetime.now(timezone.utc).isoformat()
            alert = AlertEvent(
                alert_id=str(uuid.uuid4())[:12],
                timestamp_utc=now_iso,
                severity="WARNING",
                alert_type="OOD_SUSPECTED_SYNTHESIS",
                details={
                    "ood_adapter_score": round(float(ood_score), 4),
                    "fused_score": round(float(fused_score), 4),
                    "sample_id": sample_id or "live_request"
                },
                recommended_action="Input exhibits strong unconditional GAN / diffusion synthesis profile; confidence dampened and operator notified."
            )
            self._active_alerts.append(alert)
            self._persist_alert(alert)
            return alert
        return None

    def _persist_alert(self, alert: AlertEvent):
        """Appends alert event to alerts.jsonl."""
        try:
            with open(self.alerts_file, "a", encoding="utf-8") as f:
                f.write(alert.model_dump_json() + "\n")
        except Exception as e:
            logger.error(f"[AlertManager] Failed writing alert to {self.alerts_file}: {e}")

    def get_alerts(self, since_utc: Optional[str] = None) -> List[AlertEvent]:
        """
        Retrieves alert history, optionally filtered by timestamp cutoff.
        """
        if not self.alerts_file.exists():
            return []

        alerts: List[AlertEvent] = []
        cutoff = None
        if since_utc:
            try:
                cutoff = datetime.fromisoformat(since_utc.replace("Z", "+00:00"))
            except Exception:
                pass

        try:
            with open(self.alerts_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        if cutoff:
                            ts_str = record.get("timestamp_utc")
                            if ts_str:
                                dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                                if dt < cutoff:
                                    continue
                        alerts.append(AlertEvent(**record))
                    except Exception:
                        continue
        except Exception as e:
            logger.error(f"[AlertManager] Failed reading alerts from {self.alerts_file}: {e}")

        return alerts

    def get_system_monitoring_status(self) -> Tuple[str, int, Optional[str]]:
        """
        Returns (monitoring_status, active_alerts_count, last_drift_check_utc).
        """
        recent_alerts = self.get_alerts()
        unack = [a for a in recent_alerts if not a.acknowledged]
        
        has_critical = any(a.severity == "CRITICAL" for a in unack)
        has_warning = any(a.severity == "WARNING" for a in unack)

        if has_critical:
            status = "CRITICAL"
        elif has_warning:
            status = "WARNING"
        else:
            status = "HEALTHY"

        from app.monitoring.drift_detector import DriftDetector
        last_drift = DriftDetector.get_instance().last_drift_check_utc

        return status, len(unack), last_drift
