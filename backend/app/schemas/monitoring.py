from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field


class DetectorScores(BaseModel):
    cal_xception: Optional[float] = None
    cal_gend: Optional[float] = None
    cal_trufor: Optional[float] = None
    cal_univfd: Optional[float] = None
    cal_ftcn: Optional[float] = None


class LatencyBreakdown(BaseModel):
    total: float = Field(..., description="Total pipeline processing latency in ms")
    yolo: Optional[float] = Field(None, description="YOLO object detection latency in ms")
    insightface: Optional[float] = Field(None, description="InsightFace face extraction latency in ms")
    xception: Optional[float] = Field(None, description="XceptionNet forward pass latency in ms")
    gend: Optional[float] = Field(None, description="GenD forward pass latency in ms")
    trufor: Optional[float] = Field(None, description="TruFor forward pass latency in ms")
    fusion: Optional[float] = Field(None, description="Meta-classifier evidence fusion latency in ms")


class InferenceLogEvent(BaseModel):
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    analysis_id: str
    media_type: str = Field(..., description="image or video")
    file_sha256: str = Field(..., description="SHA-256 hash of pristine media file")
    file_size_bytes: int
    input_resolution: Optional[str] = None
    preprocessed_resolution: Optional[str] = None
    fusion_mode: str = "learned_meta_v3"
    final_score: float
    final_verdict: str
    confidence: float
    detector_scores: Dict[str, Optional[float]] = Field(default_factory=dict)
    latency_ms: Dict[str, Optional[float]] = Field(default_factory=dict)
    errors: List[str] = Field(default_factory=list)


class ScoreDistribution(BaseModel):
    mean: float
    std: float
    p10: float
    p50: float
    p90: float
    p99: float


class VerdictDistribution(BaseModel):
    likely_manipulated_pct: float
    likely_authentic_pct: float
    indeterminate_pct: float
    unscannable_pct: float = 0.0


class LatencyDistribution(BaseModel):
    p50_total_ms: float
    p95_total_ms: float
    p99_total_ms: float
    per_detector_p95_ms: Dict[str, float] = Field(default_factory=dict)
    per_media_type_p95_ms: Dict[str, float] = Field(default_factory=dict)


class RollingMetricsResponse(BaseModel):
    window: str = "24h"
    calculated_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    sample_count: int
    score_distribution: ScoreDistribution
    verdict_distribution: VerdictDistribution
    latency_distribution: LatencyDistribution
    error_rate: float
    detection_rate_stability_delta: float
    status: str = "HEALTHY"


class PSITestResult(BaseModel):
    psi_value: float
    verdict: str = Field(..., description="STABLE (<0.10), MODERATE (0.10-0.25), SIGNIFICANT (>0.25)")
    is_drift: bool


class KSTestResult(BaseModel):
    d_statistic: float
    p_value: float
    is_drift: bool


class DriftReportResponse(BaseModel):
    report_id: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    baseline_window: str = "7d"
    current_window: str = "24h"
    baseline_sample_count: int
    current_sample_count: int
    score_psi: PSITestResult
    score_ks: KSTestResult
    metadata_drift: Dict[str, PSITestResult] = Field(default_factory=dict)
    detector_drift: Dict[str, PSITestResult] = Field(default_factory=dict)
    overall_drift_detected: bool
    verdict: str = Field(..., description="NO_DRIFT, MODERATE_DRIFT, CRITICAL_DRIFT")
    recommended_action: str


class AlertEvent(BaseModel):
    alert_id: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    severity: str = Field(..., description="WARNING or CRITICAL")
    alert_type: str = Field(..., description="SCORE_DRIFT, LATENCY_BREACH, ERROR_RATE, DETECTION_RATE_SHIFT")
    details: Dict[str, Any] = Field(default_factory=dict)
    recommended_action: str
    acknowledged: bool = False


class FeedbackRequest(BaseModel):
    analysis_id: str
    user_label: str = Field(..., description="correct or incorrect")
    corrected_verdict: Optional[str] = None
    comments: Optional[str] = None


class FeedbackEvent(BaseModel):
    feedback_id: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    analysis_id: str
    user_label: str
    corrected_verdict: Optional[str] = None
    comments: Optional[str] = None


class MonitoringDashboardResponse(BaseModel):
    status: str = "HEALTHY"
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    current_24h_metrics: Optional[RollingMetricsResponse] = None
    drift_status: Optional[DriftReportResponse] = None
    active_alerts: List[AlertEvent] = Field(default_factory=list)
    recent_alerts_count: int = 0
    feedback_sample_count: int = 0
    estimated_rolling_accuracy: Optional[float] = None
