# Phase 13: Meta-Fusion Feature & Partition Independence Audit Report

**Audit Date:** 2026-09-19  
**Auditor:** Senior ML Engineer & Forensics Auditor  

## 1. FF++ Partition Independence Audit

| Partition Check | Calibration Split ($N=100$) | Held-Out Split ($N=200$) | Overlap Count | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Actor ID Containment** | 50 actors | 100 actors | 0 | **PASS (Disjoint)** |
| **Video ID Containment** | 100 videos | 200 videos | 0 | **PASS (Disjoint)** |

## 2. Meta-Feature Single-Feature Discriminability & Shortcut Analysis

| Feature Name | Mean | Std Dev | Single-Feature ROC-AUC | Mutual Info | Shortcut Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `cal_gend_score` | 0.5 | 0.2047 | 0.67 | 0.1262 | CLEAN |
| `cal_univfd_score` | 0.5 | 0.034 | 0.5528 | 0.0242 | CLEAN |
| `cal_trufor_score` | 0.6239 | 0.0492 | 0.6008 | 0.0491 | CLEAN |
| `cal_ftcn_score` | 0.5 | 0.0 | 0.5 | 0.0 | CLEAN |
| `mouth_score_std` | 0.0 | 0.0 | 0.5 | 0.0 | CLEAN |
| `mouth_score_mean` | 0.5 | 0.2047 | 0.67 | 0.1262 | CLEAN |
| `eye_score_max` | 0.5 | 0.2047 | 0.67 | 0.1262 | CLEAN |
| `crf_estimate` | 0.451 | 0.0 | 0.5 | 0.0 | CLEAN |
| `is_video` | 1.0 | 0.0 | 0.5 | 0.0 | CLEAN |
| `router_tier` | 2.0 | 0.0 | 0.5 | 0.0 | CLEAN |
| `face_count` | 5.0 | 0.0 | 0.5 | 0.0 | CLEAN |

## 3. Pruning Recommendations for Priority 1

- **Drop Metadata Features**: `crf_estimate`, `is_video`, `router_tier`, `face_count` have constant/near-constant values or risk encoding dataset-specific encoding artifacts.
- **Retain Calibrated Forensic Features**: `cal_gend_score`, `cal_univfd_score`, `cal_trufor_score`, `cal_ftcn_score`, and anatomical dispersion metrics (`mouth_score_std`, `mouth_score_mean`, `eye_score_max`).
