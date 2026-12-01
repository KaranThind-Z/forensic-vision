from typing import List, Optional
from fastapi import APIRouter, Query, HTTPException, status

from app.schemas.monitoring import (
    RollingMetricsResponse,
    DriftReportResponse,
    AlertEvent,
    FeedbackRequest,
    FeedbackEvent,
    MonitoringDashboardResponse
)
from app.monitoring.rolling_metrics import RollingMetricsAggregator
from app.monitoring.alert_manager import AlertManager
from app.monitoring.drift_detector import DriftDetector
from app.monitoring.feedback import FeedbackCollector

router = APIRouter(prefix="/monitoring", tags=["Monitoring & Observability"])


@router.get("/rolling", response_model=RollingMetricsResponse)
async def get_rolling_metrics(
    window: str = Query("24h", pattern="^(24h|7d|30d)$", description="Rolling window duration: 24h, 7d, or 30d")
):
    """
    Returns rolling statistical and operational metrics (scores, verdicts, latency, error rate)
    computed across production inference logs over the specified window.
    """
    aggregator = RollingMetricsAggregator.get_instance()
    return aggregator.get_rolling_metrics(window=window)


@router.get("/alerts", response_model=List[AlertEvent])
async def get_alerts(
    since: Optional[str] = Query(None, description="ISO timestamp cutoff to filter recent alerts")
):
    """
    Returns triggered operational and drift alert events, optionally filtered since a given timestamp.
    """
    alert_mgr = AlertManager.get_instance()
    return alert_mgr.get_alerts(since_utc=since)


@router.post("/feedback", response_model=FeedbackEvent, status_code=status.HTTP_201_CREATED)
async def submit_feedback(req: FeedbackRequest):
    """
    Accepts user and reviewer verification feedback on previous analysis IDs.
    """
    collector = FeedbackCollector.get_instance()
    return collector.record_feedback(req)


@router.get("/dashboard", response_model=MonitoringDashboardResponse)
async def get_monitoring_dashboard():
    """
    Returns consolidated real-time operational dashboard telemetry:
    - 24h rolling metrics
    - Drift detection status
    - Active unacknowledged alerts
    - Feedback sample stats
    """
    aggregator = RollingMetricsAggregator.get_instance()
    alert_mgr = AlertManager.get_instance()
    drift_det = DriftDetector.get_instance()
    feedback_coll = FeedbackCollector.get_instance()

    # 1. 24h rolling metrics
    metrics_24h = aggregator.get_rolling_metrics("24h")

    # 2. Drift report
    base_events = aggregator.load_events_in_window(168)
    curr_events = aggregator.load_events_in_window(24)
    drift_rep = drift_det.evaluate_drift(base_events, curr_events)

    # 3. Active alerts
    alert_mgr.evaluate_rules(metrics=metrics_24h, drift=drift_rep)
    alerts = alert_mgr.get_alerts()
    active_alerts = [a for a in alerts if not a.acknowledged]

    # 4. Feedback stats
    fb_stats = feedback_coll.get_feedback_stats(window_days=7)

    system_status, _, _ = alert_mgr.get_system_monitoring_status()

    return MonitoringDashboardResponse(
        status=system_status,
        current_24h_metrics=metrics_24h,
        drift_status=drift_rep,
        active_alerts=active_alerts,
        recent_alerts_count=len(active_alerts),
        feedback_sample_count=fb_stats.get("sample_count", 0),
        estimated_rolling_accuracy=fb_stats.get("accuracy")
    )
