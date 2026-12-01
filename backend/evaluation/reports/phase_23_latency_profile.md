# Phase 23: Latency and Memory Profiling Report

**Execution Date:** 2026-09-26 17:53:43  
**Promoted Model:** `learned_meta_v3` (Ensemble: XceptionNet + GenD CLIP + TruFor)  
**Hardware Profile:** NVIDIA RTX 2050 (4 GB VRAM) / CUDA Enabled  

---

## 1. Latency & Throughput Benchmark

| Pipeline Mode | Input Resolution | Sample Count | Mean Latency | Median Latency | p95 Latency | SLA Target | Status |
|---|---|---|---|---|---|---|---|
| **Single Image** | 1080p (1920x1080) | 20 runs | **23.378 s** | **23.378 s** | **23.530 s** | $\le 8.0$ s | FAIL |
| **Video Stream** | ~10s (8 frames sampled) | 10 videos | **6.839 s** | **4.588 s** | **17.514 s** | $\le 45.0$ s | PASS |

---

## 2. Memory Footprint Profile

| Memory Resource | Allocated Post-Load | Peak Usage During Inference | Capacity Limit | Safety Margin | Status |
|---|---|---|---|---|---|
| **GPU VRAM** | 1.21 GB | **1.37 GB** | 4.00 GB (3.5 GB SLA) | +2.13 GB | PASS |
| **System RAM** | 0.94 GB | **7.93 GB** | System Limit | N/A | OK |

---

## 3. SLA & Performance Audit

1. **Image Inference Latency:** $p_{95} = 23.530$s $\le 8.0$s -> **FAIL**
2. **Video Inference Latency:** $p_{95} = 17.514$s $\le 45.0$s -> **PASS**
3. **Peak VRAM Safety:** 1.37 GB $\le 3.5$ GB -> **PASS**

The multi-detector stack operates safely within the 4GB VRAM envelope of the RTX 2050, requiring no tensor swapping or OOM fallbacks during normal multi-frame inference.
