# Phase 21 Priority 0: FTCN Architecture Mismatch Forensic Diagnosis

**Date**: 2026-09-26  
**Status**: DIAGNOSED (STOP GATE SATISFIED)  
**Target Checkpoint**: `backend/evaluation/zero_training_detectors/checkpoints/ftcn_tt.pth`  
**Checkpoint SHA-256**: `3d08fc78174bbfdb3fbede317b95dcac9095202ed7113649eecf6e2ef5ee77d8`

---

## 1. File Location & Code Review

- **Adapter File**: [`backend/evaluation/zero_training_detectors/video/ftcn_adapter.py`](file:///e:/Uni,DF/forensic-vision/backend/evaluation/zero_training_detectors/video/ftcn_adapter.py)
- **Adapter Model Class**: `FTCNNet` (lines 87–118)
- **Weight Loading Routine**: Lines 147–154:
  ```python
  self.model = FTCNNet(num_classes=1)
  state_dict = torch.load(self.checkpoint_path, map_location=self.device)
  try:
      self.model.load_state_dict(state_dict, strict=False)
  except Exception as e:
      print(f"[FTCN] Partial state_dict match: {e}")
  ```

---

## 2. Side-by-Side Comparison: Official FTCN (ICCV 2021) vs Our Adapter

| Dimension | Official FTCN (Zheng et al., ICCV 2021) | Our Existing Adapter (`ftcn_adapter.py`) | Mismatch Impact |
| :--- | :--- | :--- | :--- |
| **Backbone Architecture** | Modified 3D ResNet-50 (`s1`, `s2`, `s3`, `s4`) with 1x1 spatial convolutions | Custom 4-stage `TemporalBlock` hierarchy (`stem`, `layer1..4`) | **FATAL**: Key naming and topology completely incompatible. |
| **Stem Conv Layer** | `nn.Conv3d(3, 64, kernel_size=(5, 1, 1), stride=(1, 1, 1), padding=(2, 0, 0))` | `nn.Conv3d(3, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3))` | **FATAL**: Official uses $1\times 1$ spatial kernel to suppress spatial bias; adapter used $7\times 7$ spatial kernel. |
| **Spatial Downsampling** | Decomposed: Conv spatial stride is 1; downsampling via `nn.MaxPool3d((1, 2, 2))` appended to BN | Conventional Conv strides with spatial downsampling inside convs | Incompatible layer structure and tensor intermediate sizes. |
| **Temporal Pooling** | Pathway temporal pooling: `MaxPool3d((2, 1, 1))` compresses $T=32 \to 16$ tokens | No pathway pool; uses final `AdaptiveAvgPool3d((1, 1, 1))` | Destroys frame-to-frame sequence structure. |
| **Spatial Pooling** | `nn.AvgPool3d((1, 14, 14))` preserves 16 temporal tokens of dimension 1024 | Global `AdaptiveAvgPool3d((1, 1, 1))` collapses all space and time to 1 vector | Transformer tokens missing entirely. |
| **Classifier Head** | **Temporal Transformer** (`time_T`): 16 time tokens + 1 CLS token = 17 tokens, 8-head self-attention, MLP head | Single linear layer `nn.Linear(512, 1)` | Official temporal self-attention mechanism omitted. |
| **Input Normalization** | Raw $[0, 255]$ scale normalized: `mean = [123.675, 116.28, 103.53]`, `std = [58.395, 57.12, 57.375]` | Standard $[0, 1]$ scale `transforms.ToTensor()` followed by `transforms.Normalize([0.485, ...])` | Input values scaled down by $255\times$, causing severe activation collapse. |
| **Input Tensor Shape** | `[B, 3, 32, 224, 224]` (32 equidistant face crops) | `[1, 3, T, 224, 224]` | Compatible shape, but wrong value scaling. |
| **Total Checkpoint Keys** | **275 keys** (`resnet.s1...`, `resnet.s4...`, `resnet.head.time_T...`) | **56 keys** (`stem...`, `layer1..4...`, `fc...`) | **0 / 275 keys matched (0.0% match rate)**. |

---

## 3. Root Cause Determination

The "architecture mismatch" is **(b) complete weight loading failure due to an incompatible hand-written placeholder class**, compounded by **(a) input tensor normalization scale mismatch**:

1. **Zero Weights Loaded (100% Random Initialization)**:
   - The checkpoint `ftcn_tt.pth` contains 275 keys structured for a SlowFast/ResNet-3D backbone with a Temporal Transformer head.
   - The class `FTCNNet` defined in `ftcn_adapter.py` had only 56 keys with completely different module names (`stem`, `layer1.conv1`, etc.).
   - Calling `self.model.load_state_dict(state_dict, strict=False)` loaded **0 out of 56 keys**.
   - As a result, the adapter was evaluating video sequences using randomly initialized weights, producing meaningless, near-constant output.

2. **Input Normalization Scaling**:
   - The official inference pipeline (`test_on_raw_video.py`) subtracts `mean = [0.485*255, 0.456*255, 0.406*255]` directly from $[0, 255]$ uint8 pixels.
   - The adapter was passing $[0, 1]$ float tensors to standard ImageNet normalization, resulting in inputs that were a factor of $255$ smaller than the model's trained dynamic range.

3. **Resolution & Repair Verification**:
   - By constructing the true `FullFTCN` model matching the official ICCV 2021 architecture (Stem with $(5, 1, 1)$ conv, 3D bottleneck stages s2, s3, s4 with decomposed spatial MaxPool, and Temporal Transformer head `time_T`), we verified that **275 / 275 keys (100.0%) load with `strict=True`** with zero missing and zero unexpected keys.
