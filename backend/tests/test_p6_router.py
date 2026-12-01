import io
import pytest
from PIL import Image
import numpy as np

from app.services.quality_router import route_compression_profile, COMPRESSION_PROFILES
from app.schemas.analysis import QualityMetrics, QualityEvidenceSummary, QualityStatus


def test_quality_router_lossless_png():
    tier, quality, weights = route_compression_profile(filename="sample.png")
    assert tier == "PRISTINE"
    assert weights == COMPRESSION_PROFILES["PRISTINE"]
    assert weights["trufor"] == 0.45
    assert weights["gend"] == 0.20


def test_quality_router_video_frame():
    tier, quality, weights = route_compression_profile(is_video_frame=True)
    assert tier == "HEAVY"
    assert weights == COMPRESSION_PROFILES["HEAVY"]
    assert weights["trufor"] == 0.0
    assert weights["gend"] == 0.90


def test_quality_router_jpeg_tiers():
    # Synthetic High-Q JPEG
    img = Image.new("RGB", (100, 100), color=(128, 128, 128))
    buf_high = io.BytesIO()
    img.save(buf_high, format="JPEG", quality=95)
    tier_high, q_high, weights_high = route_compression_profile(image_bytes=buf_high.getvalue(), filename="high.jpg")
    assert tier_high == "PRISTINE"
    assert weights_high["trufor"] == 0.45

    # Synthetic Low-Q JPEG
    buf_low = io.BytesIO()
    img.save(buf_low, format="JPEG", quality=40)
    tier_low, q_low, weights_low = route_compression_profile(image_bytes=buf_low.getvalue(), filename="low.jpg")
    assert tier_low == "HEAVY"
    assert weights_low["trufor"] == 0.0
    assert weights_low["gend"] == 0.90


def test_schema_quality_evidence_summary_compression():
    qm = QualityMetrics(
        variance=50.0,
        brightness=120.0,
        blur_score=45.0,
        compression_tier="PRISTINE",
        estimated_jpeg_quality=95
    )
    assert qm.compression_tier == "PRISTINE"
    assert qm.estimated_jpeg_quality == 95

    q_ev = QualityEvidenceSummary(
        scannable=True,
        compression_tier="PRISTINE",
        compression_profile=COMPRESSION_PROFILES["PRISTINE"],
        status=QualityStatus.GOOD
    )
    assert q_ev.compression_tier == "PRISTINE"
    assert q_ev.compression_profile["trufor"] == 0.45
