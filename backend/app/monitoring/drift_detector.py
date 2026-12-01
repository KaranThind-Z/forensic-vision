import os
import sys
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from app.core.config import settings
from app.core.logging_config import logger
from app.schemas.monitoring import (
    DriftReportResponse,
    PSITestResult,
    KSTestResult
)


class DriftDetector:
    """
    Computes statistical drift metrics (PSI, Kolmogorov-Smirnov) across model prediction
    distributions and input metadata features against a rolling baseline.
    """
    _instance: Optional["DriftDetector"] = None

    @classmethod
    def get_instance(cls) -> "DriftDetector":
        if cls._instance is None:
            cls._instance = DriftDetector()
        return cls._instance

    def __init__(self, drift_dir: Optional[Path] = None):
        self.drift_dir = drift_dir or settings.MONITORING_DRIFT_DIR
        self.drift_dir.mkdir(parents=True, exist_ok=True)
        self.last_drift_check_utc: Optional[str] = None
        self.last_report: Optional[DriftReportResponse] = None

    @staticmethod
    def calculate_psi(
        baseline: np.ndarray,
        current: np.ndarray,
        num_bins: int = 10,
        epsilon: float = 1e-4
    ) -> PSITestResult:
        """
        Calculates Population Stability Index (PSI) over 10 quantile bins with smoothing.
        PSI < 0.10: Stable, 0.10 - 0.25: Moderate shift, > 0.25: Significant drift.
        """
        if len(baseline) == 0 or len(current) == 0:
            return PSITestResult(psi_value=0.0, verdict="STABLE", is_drift=False)

        # Equal interval bins for probabilities [0, 1] or quantiles for continuous variables
        min_val = min(float(np.min(baseline)), float(np.min(current)))
        max_val = max(float(np.max(baseline)), float(np.max(current)))
        
        if min_val == max_val:
            return PSITestResult(psi_value=0.0, verdict="STABLE", is_drift=False)

        # 10 uniform bins
        bins = np.linspace(min_val, max_val, num_bins + 1)
        bins[0] = -np.inf
        bins[-1] = np.inf

        base_counts, _ = np.histogram(baseline, bins=bins)
        curr_counts, _ = np.histogram(current, bins=bins)

        # Normalize with epsilon smoothing to prevent div by zero
        base_pct = (base_counts + epsilon) / (len(baseline) + num_bins * epsilon)
        curr_pct = (curr_counts + epsilon) / (len(current) + num_bins * epsilon)

        # PSI formula: sum((curr_pct - base_pct) * ln(curr_pct / base_pct))
        psi_val = float(np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct)))
        psi_val = round(max(0.0, psi_val), 4)

        if psi_val < 0.10:
            verdict = "STABLE"
        elif psi_val <= 0.25:
            verdict = "MODERATE"
        else:
            verdict = "SIGNIFICANT"

        is_drift = bool(psi_val >= settings.ALERT_PSI_THRESHOLD)
        return PSITestResult(psi_value=psi_val, verdict=verdict, is_drift=is_drift)

    @staticmethod
    def calculate_ks_test(
        baseline: np.ndarray,
        current: np.ndarray
    ) -> KSTestResult:
        """
        Executes two-sample Kolmogorov-Smirnov test to detect non-parametric distribution shifts.
        """
        if len(baseline) < 5 or len(current) < 5:
            return KSTestResult(d_statistic=0.0, p_value=1.0, is_drift=False)

        res = stats.ks_2samp(baseline, current)
        d_stat = round(float(res.statistic), 4)
        p_val = round(float(res.pvalue), 6)

        is_drift = bool(d_stat >= settings.ALERT_KS_D_THRESHOLD and p_val < settings.ALERT_KS_P_THRESHOLD)
        return KSTestResult(d_statistic=d_stat, p_value=p_val, is_drift=is_drift)

    def evaluate_drift(
        self,
        baseline_events: List[Dict[str, Any]],
        current_events: List[Dict[str, Any]],
        baseline_window: str = "7d",
        current_window: str = "24h"
    ) -> DriftReportResponse:
        """
        Runs comprehensive statistical drift detection on score outputs, sub-detectors, and input metadata.
        """
        self.last_drift_check_utc = datetime.now(timezone.utc).isoformat()
        report_id = str(uuid.uuid4())[:12]

        n_base = len(baseline_events)
        n_curr = len(current_events)

        if n_base == 0 or n_curr == 0:
            default_report = DriftReportResponse(
                report_id=report_id,
                baseline_window=baseline_window,
                current_window=current_window,
                baseline_sample_count=n_base,
                current_sample_count=n_curr,
                score_psi=PSITestResult(psi_value=0.0, verdict="STABLE", is_drift=False),
                score_ks=KSTestResult(d_statistic=0.0, p_value=1.0, is_drift=False),
                metadata_drift={},
                detector_drift={},
                overall_drift_detected=False,
                verdict="NO_DRIFT",
                recommended_action="Insufficient baseline or current samples for drift detection. Continue monitoring."
            )
            self.last_report = default_report
            return default_report

        # 1. Output Score Distributions
        base_scores = np.array([float(e.get("final_score", 0.5)) for e in baseline_events], dtype=float)
        curr_scores = np.array([float(e.get("final_score", 0.5)) for e in current_events], dtype=float)

        score_psi = self.calculate_psi(base_scores, curr_scores)
        score_ks = self.calculate_ks_test(base_scores, curr_scores)

        # 2. Metadata Drift: File Size
        base_sizes = np.array([float(e.get("file_size_bytes", 0)) for e in baseline_events if e.get("file_size_bytes")], dtype=float)
        curr_sizes = np.array([float(e.get("file_size_bytes", 0)) for e in current_events if e.get("file_size_bytes")], dtype=float)
        size_psi = self.calculate_psi(base_sizes, curr_sizes)

        # 3. Metadata Drift: Input Resolution Pixels
        def parse_pixels(e: Dict[str, Any]) -> Optional[float]:
            res = e.get("input_resolution")
            if res and "x" in res:
                try:
                    w, h = map(int, res.split("x"))
                    return float(w * h)
                except Exception:
                    pass
            return None

        base_pix = np.array([p for e in baseline_events if (p := parse_pixels(e)) is not None], dtype=float)
        curr_pix = np.array([p for e in current_events if (p := parse_pixels(e)) is not None], dtype=float)
        res_psi = self.calculate_psi(base_pix, curr_pix)

        meta_drift = {
            "file_size": size_psi,
            "resolution": res_psi
        }

        # 4. Per-Detector Score Drift
        detector_keys = ["cal_xception", "cal_gend", "cal_trufor", "cal_univfd"]
        det_drift: Dict[str, PSITestResult] = {}
        for det_k in detector_keys:
            base_det = np.array([
                float(e["detector_scores"][det_k])
                for e in baseline_events
                if "detector_scores" in e and e["detector_scores"].get(det_k) is not None
            ], dtype=float)
            curr_det = np.array([
                float(e["detector_scores"][det_k])
                for e in current_events
                if "detector_scores" in e and e["detector_scores"].get(det_k) is not None
            ], dtype=float)
            if len(base_det) > 0 and len(curr_det) > 0:
                det_drift[det_k] = self.calculate_psi(base_det, curr_det)

        # 5. Overall Synthesis
        overall_drift = bool(
            score_psi.is_drift or score_ks.is_drift or
            any(v.is_drift for v in meta_drift.values()) or
            any(v.is_drift for v in det_drift.values())
        )

        if score_psi.psi_value > 0.25 or (score_ks.is_drift and score_psi.psi_value > 0.15):
            verdict = "CRITICAL_DRIFT"
            rec = "Significant model output drift detected. Investigate data distribution changes and consider model calibration re-evaluation."
        elif score_psi.verdict == "MODERATE" or score_ks.is_drift or any(v.is_drift for v in meta_drift.values()):
            verdict = "MODERATE_DRIFT"
            rec = "Moderate distribution shift observed in model outputs or metadata. Monitor prediction trends over next 24 hours."
        else:
            verdict = "NO_DRIFT"
            rec = "Prediction distributions and input metadata characteristics are statistically stable."

        report = DriftReportResponse(
            report_id=report_id,
            baseline_window=baseline_window,
            current_window=current_window,
            baseline_sample_count=n_base,
            current_sample_count=n_curr,
            score_psi=score_psi,
            score_ks=score_ks,
            metadata_drift=meta_drift,
            detector_drift=det_drift,
            overall_drift_detected=overall_drift,
            verdict=verdict,
            recommended_action=rec
        )

        self.last_report = report
        self.persist_report(report)
        return report

    def persist_report(self, report: DriftReportResponse):
        """Saves daily drift report JSON to disk."""
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        report_file = self.drift_dir / f"drift_{date_str}.json"
        try:
            with open(report_file, "w", encoding="utf-8") as f:
                f.write(report.model_dump_json(indent=2))
        except Exception as e:
            logger.error(f"[DriftDetector] Failed persisting report to {report_file}: {e}")
