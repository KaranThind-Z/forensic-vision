# Phase 19 Feature Extraction Verification Report

- **Timestamp**: 2026-09-26 06:03:04 UTC
- **Status**: PASS

## 1. Split Row Counts and Schema Integrity

| Split | Expected Rows | Actual Rows | Zero NaN? | Header Check |
| :--- | :--- | :--- | :--- | :--- |
| Validation | 200 | 200 | PASS (0 NaNs) | PASS |
| Test | 200 | 200 | PASS (0 NaNs) | PASS |
| Training | 1000 | 1000 | PASS (0 NaNs) | PASS |

## 2. Feature Distributions (Mean ± Std per Class)

| Split | Feature | Authentic (y=0) Mean ± Std | Manipulated (y=1) Mean ± Std | Overall Std (>0.01?) |
| :--- | :--- | :--- | :--- | :--- |
| Validation | `cal_gend` | 0.4305 ± 0.0779 | 0.6989 ± 0.2844 | 0.2480 (PASS) |
| Validation | `cal_trufor` | 0.6141 ± 0.0265 | 0.6172 ± 0.0229 | 0.0248 (PASS) |
| Test | `cal_gend` | 0.4216 ± 0.0514 | 0.6307 ± 0.2640 | 0.2170 (PASS) |
| Test | `cal_trufor` | 0.6050 ± 0.0325 | 0.6145 ± 0.0267 | 0.0301 (PASS) |
| Training | `cal_gend` | 0.4264 ± 0.0747 | 0.7139 ± 0.2773 | 0.2488 (PASS) |
| Training | `cal_trufor` | 0.6066 ± 0.0303 | 0.6116 ± 0.0300 | 0.0303 (PASS) |

## 3. Actor-Disjointness Verification Across Extracted Data

- **Train Actor Count**: 600
- **Val Actor Count**: 120
- **Test Actor Count**: 120
- **Train ∩ Val Overlap**: 0 (PASS: 0)
- **Train ∩ Test Overlap**: 0 (PASS: 0)
- **Val ∩ Test Overlap**: 0 (PASS: 0)
- **Disjointness Overall Result**: PASS

## 4. Null-Hypothesis Control Check

- **Permuted Label Runs (N=3)**: [0.508, 0.5212, 0.5047]
- **Mean Null-Control AUC**: 0.5113
- **Expected Range**: [0.40, 0.60]
- **Result**: PASS

## 5. Determinism Verification

- **Sample Evaluations**: 3 samples scored twice on live backbones
- **Max Score Difference**: 0.00000000
- **Threshold**: <= 1e-5
- **Result**: PASS

## 6. GPU Memory & CPU Fallback Audit

- **Total Fallback Events**: 0
- No CPU fallbacks occurred; all remaining samples succeeded on CUDA with per-sample `torch.cuda.empty_cache()` cleanup.
