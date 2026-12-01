"""
Candidate D Experimental Fusion Engine (Phase 10.5).

Implements the Candidate D (Unified Multi-Factor Video Evidence Fusion) decision logic
as formally specified in Phase 10.4.

ISOLATED EXPERIMENTAL IMPLEMENTATION ONLY.
DO NOT USE IN PRODUCTION RUNTIME.
"""

from typing import Any, Dict, List, Optional, Tuple
from evaluation.experimental.candidate_d_config import CandidateDConfig


class CandidateDFusionEngine:
    """
    Experimental Candidate D Decision Logic for Video Evidence.
    
    Implements 1:1 conceptual symmetry with image fusion:
    1. Whole-frame AI generation (UnivFD high synthetic likelihood)
    2. Corroborated localized manipulation (Peak >= 0.70 AND Forgery >= 0.60 AND Spatial Overlap >= 0.30 AND Persistent)
    3. Conflicting / Uncorroborated local peak vs authentic global baseline -> INDETERMINATE
    4. Authentic baseline -> LIKELY_AUTHENTIC
    """

    @classmethod
    def evaluate_sample(
        cls,
        univfd_synthetic_probability: Optional[float],
        trufor_peak_local_evidence: Optional[float],
        trufor_forgery_score: Optional[float],
        subject_max_anomaly_overlap_pct: Optional[float],
        video_persistent_anomaly: Optional[bool],
        video_suspicious_frame_pct: Optional[float] = None,
        config: Optional[CandidateDConfig] = None,
    ) -> Tuple[str, str, str]:
        """
        Synthesizes candidate verdict, confidence, and decision rationale.
        
        Returns:
            (verdict, confidence, decision_reason)
        """
        cfg = config or CandidateDConfig()

        g_synth = univfd_synthetic_probability if univfd_synthetic_probability is not None else 0.0
        l_peak = trufor_peak_local_evidence if trufor_peak_local_evidence is not None else 0.0
        f_score = trufor_forgery_score if trufor_forgery_score is not None else 0.0
        overlap = (subject_max_anomaly_overlap_pct or 0.0) / 100.0 if (subject_max_anomaly_overlap_pct or 0.0) > 1.0 else (subject_max_anomaly_overlap_pct or 0.0)
        is_persistent = bool(video_persistent_anomaly)
        susp_pct = video_suspicious_frame_pct or 0.0

        # 1. Whole-Frame AI Generation Priority
        if g_synth >= cfg.GLOBAL_SYNTHETIC_HIGH:
            conf = "HIGH" if (is_persistent or susp_pct >= 30.0) else "MEDIUM"
            return (
                "LIKELY_AI_GENERATED",
                conf,
                f"Candidate D: Strong whole-frame synthetic generation markers (UnivFD: {g_synth*100:.1f}%) consistently detected.",
            )

        # 2. Corroborated Localized Video Manipulation (Strict 4-Point Gate)
        # Condition A: High TruFor peak (>= 0.70)
        # Condition B: High/Moderate TruFor whole-frame forgery score (>= 0.60)
        # Condition C: Spatial overlap with detected subject/face (>= 30% or >= 0.30)
        # Condition D: Temporal persistence
        has_high_peak = l_peak >= cfg.LOCAL_PEAK_HIGH_EVIDENCE
        has_forgery_corroboration = f_score >= cfg.FORGERY_SCORE_MODERATE
        has_spatial_overlap = overlap >= cfg.SPATIAL_OVERLAP_STRONG
        
        if has_high_peak and has_forgery_corroboration and has_spatial_overlap and is_persistent:
            return (
                "LIKELY_MANIPULATED",
                "HIGH",
                f"Candidate D: Corroborated localized manipulation (peak: {l_peak:.2f}, forgery: {f_score:.2f}, overlap: {overlap*100:.1f}%, persistent anomaly).",
            )

        # 2b. Strong Multi-Head TruFor Corroboration with Persistent Anomaly (Even if face overlap is partial)
        # When both peak >= 0.75 and forgery score >= 0.70 persist across timeline
        if l_peak >= 0.75 and f_score >= 0.70 and is_persistent:
            return (
                "LIKELY_MANIPULATED",
                "HIGH",
                f"Candidate D: Strong multi-head TruFor corroboration (peak: {l_peak:.2f}, forgery: {f_score:.2f}, persistent anomaly).",
            )

        # 3. Conflicting / Uncorroborated Anomaly against Authentic Global Baseline
        # Global is authentic (<= 0.35) and either peak is high but forgery score is low/unsupported, or no spatial overlap
        is_global_authentic = g_synth <= cfg.GLOBAL_AUTHENTIC_LOW
        if is_global_authentic and (has_high_peak or l_peak >= cfg.LOCAL_PEAK_MODERATE_EVIDENCE):
            # If peak is elevated but uncorroborated by forgery score (f_score < 0.60)
            if not has_forgery_corroboration:
                return (
                    "INDETERMINATE",
                    "LOW",
                    f"Candidate D: Conflicting evidence — elevated localized peak ({l_peak:.2f}) uncorroborated by whole-frame forgery score ({f_score:.2f}) against authentic global baseline ({g_synth*100:.1f}%).",
                )
            # If peak and forgery score are elevated but spatial overlap is absent
            if not has_spatial_overlap and overlap < cfg.SPATIAL_OVERLAP_MINIMAL:
                return (
                    "INDETERMINATE",
                    "LOW",
                    f"Candidate D: Localized anomalies present ({l_peak:.2f}) but lack spatial association with tracked subjects ({overlap*100:.1f}% overlap).",
                )

        # 4. Authentic Video Baseline
        # Global is authentic (<= 0.35) and forgery score is low (< 0.45) and local peak is low or uncorroborated
        if is_global_authentic and f_score < cfg.FORGERY_SCORE_LOW:
            return (
                "LIKELY_AUTHENTIC",
                "HIGH" if not is_persistent else "MEDIUM",
                f"Candidate D: Consistent authentic characteristics (UnivFD: {g_synth*100:.1f}%, TruFor forgery: {f_score:.2f}, peak: {l_peak:.2f}).",
            )

        # 5. Weak / Inconclusive Fallback
        return (
            "INDETERMINATE",
            "LOW",
            f"Candidate D: Inconclusive multi-modal evidence convergence (UnivFD: {g_synth:.2f}, peak: {l_peak:.2f}, forgery: {f_score:.2f}).",
        )
