import json
import numpy as np
import pytest
from app.monitoring.rolling_metrics import RollingMetricsAggregator


def test_rolling_metrics_computation_matches_manual_stats():
    """Verify rolling metric statistical calculations on 1000 synthetic events."""
    np.random.seed(42)
    n = 1000
    scores = np.random.beta(2, 2, size=n)  # Synthetic scores around 0.5
    latencies = np.random.normal(loc=5000, scale=1000, size=n).clip(1000, 15000)

    synthetic_events = []
    for i in range(n):
        s = float(scores[i])
        lat = float(latencies[i])
        verd = "LIKELY_MANIPULATED" if s >= 0.65 else ("LIKELY_AUTHENTIC" if s <= 0.35 else "INDETERMINATE")
        has_error = (i % 50 == 0)  # 2% error rate

        synthetic_events.append({
            "analysis_id": f"syn_{i}",
            "media_type": "image" if i % 2 == 0 else "video",
            "file_sha256": "0" * 64,
            "file_size_bytes": 100000,
            "final_score": s,
            "final_verdict": verd,
            "confidence": 0.8,
            "latency_ms": {
                "total": lat,
                "yolo": 100,
                "trufor": lat * 0.6
            },
            "errors": ["Sample timeout error"] if has_error else []
        })

    aggregator = RollingMetricsAggregator()
    metrics = aggregator.compute_metrics_from_events(synthetic_events, window="24h")

    # Verify score stats
    expected_mean = float(np.mean(scores))
    expected_std = float(np.std(scores))
    expected_p50 = float(np.percentile(scores, 50))
    expected_p95_lat = float(np.percentile(latencies, 95))

    assert abs(metrics.score_distribution.mean - expected_mean) < 1e-3
    assert abs(metrics.score_distribution.std - expected_std) < 1e-3
    assert abs(metrics.score_distribution.p50 - expected_p50) < 1e-3
    assert abs(metrics.latency_distribution.p95_total_ms - expected_p95_lat) < 50.0  # ms tolerance
    assert abs(metrics.error_rate - 0.02) < 1e-3
    assert metrics.sample_count == 1000
