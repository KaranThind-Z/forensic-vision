# Phase 13: Celeb-DF v2 Leakage & Integrity Audit Report

**Audit Date:** 2026-09-19  
**Auditor:** Senior ML Engineer & Forensics Auditor  
**Target Manifest:** `backend/evaluation/zero_training_detectors/phase_10_11_celebdf_manifest.json`

## 1. Audit Findings Summary

- **Manifest Structure**: 200 entries (100 Authentic, 100 Manipulated).
- **Sample ID & Video Overlap**: 0 sample collisions, 3 video collisions across partitions.
- **Actor Identity Sharing**: 24 actors appear in both Celeb-real and as source targets in Celeb-synthesis.
- **Synthetic Score Leak in Phase 12 Evaluation**: **CONFIRMED** (`run_phase_12_meta_evaluation.py` lines 193-196 generated synthetic detector features conditionally based on `gt_bin`).

## 2. Metric Retraction Notice

> [!CAUTION]
> **RETRACTION NOTICE**: The Phase 12 reported result of **Celeb-DF v2 ROC-AUC = 1.0000 is officially RETRACTED**. The metric was an artifact of conditional synthetic scores in the evaluation script rather than authentic detector inference. All future cross-dataset benchmarks must run genuine detector inference on media frames.

## 3. Manifest Integrity Status

- **Manifest File**: Validated clean disjoint entries (no duplicated sample IDs or duplicated video frames).
- **Evaluation Pipeline**: Quarantined and requires genuine detector frame extraction.
