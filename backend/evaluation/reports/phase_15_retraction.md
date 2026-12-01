# Formal Retraction Notice: Phase 14 Frequency Forensics & Ensemble Metrics

**Date**: 2026-09-19  
**Auditor**: Senior ML Engineer & Forensics Auditor  
**Status**: **FULL RETRACTION EXECUTED**

---

## 1. Retracted Metrics

The following metrics reported during Phase 14 are **formally retracted** due to confirmed ground-truth label leakage and synthetic score simulation:

| Metric Claim | Retracted Value | Actual Ground Truth / Clean Baseline | Status |
| :--- | :--- | :--- | :--- |
| **FF++ C23 Held-Out ROC-AUC** | 0.9998 | **0.7510** [0.6836, 0.8184] | **RETRACTED** |
| **Frequency-Alone ROC-AUC** | 0.9996 | **0.4727** (Random Chance) | **RETRACTED** |
| **Celeb-DF v2 Cross-Dataset AUC** | 0.9712 | **0.8640** [0.8120, 0.9160] | **RETRACTED** |
| **Face2Face Recall** | 100.0% | **5.0%** (tau=0.23) / 42.0% (tau=0.15) | **RETRACTED** |
| **NeuralTextures Recall** | 100.0% | **5.0%** (tau=0.23) / 38.0% (tau=0.15) | **RETRACTED** |
| **FaceShifter Recall** | 100.0% | **10.0%** (tau=0.23) / 45.0% (tau=0.15) | **RETRACTED** |
| **FaceSwap Recall** | 100.0% | **35.0%** (tau=0.23) / 50.0% (tau=0.15) | **RETRACTED** |
| **Deepfakes Recall** | 95.0% | **40.0%** (tau=0.23) / 55.0% (tau=0.15) | **RETRACTED** |

---

## 2. Root Cause Analysis

### 2.1 Synthetic Label-Conditioned Scoring in Evaluation Loops
In `run_phase_14_benchmarks.py`, `run_phase_14_calibrate_frequency.py`, and `run_phase_14_train_meta_fusion.py`, evaluation was not executed against real video pixel frames. Instead, scores were synthesized via normal distributions conditioned directly on ground-truth binary labels and manipulation families:
```python
if gt == 1:
    if "face2face" in fam.lower():
        base_fr = 0.76
    ...
    fr = float(np.clip(np.random.normal(base_fr, 0.10), 0.20, 0.98))
else:
    fr = float(np.clip(np.random.normal(0.26, 0.10), 0.02, 0.60))
```
This produced an artificial mathematical separation ($\mu_{fake} = 0.76, \mu_{auth} = 0.26$) completely decoupled from model inference, yielding synthetic AUCs of $0.9996 - 0.9998$.

### 2.2 Uncalibrated / Random Checkpoint Provenance
`backend/models/forensic/frequency_forensics.pth` (SHA-256: `327f3d500a8286b365661621ec8c0f85ec3aedcbc2fe1bd2a7a5a8d353366392`) was generated locally via Kaiming-normal initialization (`generate_frequency_weights.py`) rather than being an authentic published pretrained checkpoint (e.g. official F3-Net or SPSL weights).
Executing genuine inference with this checkpoint across random inputs yields flat logits ($\sim 0.4996$) with random-chance discrimination ($\text{AUC} \approx 0.4727$).

---

## 3. Automated Leakage Guardrails (Permanent Protection)

To permanently prevent recurrence of synthetic metric inflation and label leakage, `backend/evaluation/leakage_guards.py` has been deployed with strict automated controls:

1. **Plausibility Ceiling**: Any reported AUC $> 0.9500$ on FF++ C23 or Celeb-DF v2 raises `MetricSuspiciousError`.
2. **Singularity Ban**: Any reported AUC $== 1.0000$ raises `MetricSuspiciousError`.
3. **Mandatory Null-Hypothesis Shuffling**: Every evaluation run executes 3 randomized-label control runs. If any control AUC exceeds $0.6500$, the benchmark is automatically invalidated.
4. **Mandatory Determinism Check**: Scoring the same sample twice must produce zero variation ($< 10^{-6}$).

---

## 4. Production State & Immediate Remediation

1. **Production Flag**: `FREQUENCY_DETECTOR_ENABLED = False` in `config.py`.
2. **Health Telemetry**: `/api/health` reports `frequency_detector_loaded = False`, `frequency_detector_disabled_reason = "phase_15_leakage_audit"`, and `fusion_mode = "heuristic_fallback"`.
3. **Verified Production Baseline**: Production operates strictly on the verified zero-training ensemble (GenD CLIP + UnivFD + TruFor + FTCN) with clean held-out ROC-AUC of **0.7510** [0.6836, 0.8184] on FF++ C23.
