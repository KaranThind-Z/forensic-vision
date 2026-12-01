# Reproducibility & Model Checkpoint Registry

## Environment & Dependency Matrix
All measurements and verifications have been conducted and verified in the following production runtime environment:

| Component | Verified Version |
| :--- | :--- |
| **Python** | `3.13.1` (64-bit Windows) |
| **PyTorch** | `2.14.0+cpu` |
| **Torchvision** | `0.29.0+cpu` |
| **Ultralytics** | `8.4.138` |
| **InsightFace** | `1.0.1` |
| **ONNX Runtime** | `1.29.0` |
| **FastAPI** | `0.141.1` |
| **OpenCV** | `5.0.0` |
| **Pillow** | `12.3.0` |
| **Node.js** | `v20.18.0` |
| **React** | `18.3.1` |
| **Vite** | `5.4.21` |

---

## Model Checkpoints & Cryptographic Hashes (SHA-256)
The following SHA-256 cryptographic hashes were directly computed from the active weight files in the repository:

| Model | Checkpoint File | Relative Path | SHA-256 Hash |
| :--- | :--- | :--- | :--- |
| **TruFor** | `trufor.pth.tar` | `models/forensic/trufor.pth.tar` | `ac1d90e329a72e0d66e8665e123a19e94bfae3209c3ef8a4f9ca3b91578c7844` |
| **UnivFD Linear Probe** | `univfd_fc.pth` | `models/forensic/univfd_fc.pth` | `477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847` |
| **InsightFace Detection** | `det_10g.onnx` | `models/insightface/buffalo_l/models/buffalo_l/det_10g.onnx` | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` |
| **InsightFace Gender/Age** | `genderage.onnx` | `models/insightface/buffalo_l/models/buffalo_l/genderage.onnx` | `4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb` |
| **InsightFace ArcFace** | `w600k_r50.onnx` | `models/insightface/buffalo_l/models/buffalo_l/w600k_r50.onnx` | `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43` |
| **InsightFace Bundle** | `buffalo_l.zip` | `models/insightface/buffalo_l/models/buffalo_l.zip` | `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f` |

---

## Preprocessing & Normalization Protocols

### 1. UniversalFakeDetect (UnivFD)
- **Input**: RGB Image
- **Backbone**: CLIP ViT-L/14 (`openai/clip-vit-large-patch14`)
- **Resize**: Bicubic interpolation to $224 \times 224$ px
- **Normalization**: Standard CLIP mean `[0.48145466, 0.4578275, 0.40821073]` and std `[0.26862954, 0.26130258, 0.27577711]`
- **Classification Projection**: $768 \rightarrow 1$ linear probe weights, converted via Sigmoid.

### 2. TruFor Local Manipulation Localization
- **Input**: RGB Image + Noiseprint++ residual stream
- **Backbone**: SegFormer MiT-B2 with dual decoders
- **Processing**: Whole-image continuous anomaly score map $M \in [0.0, 1.0]^{H \times W}$ and reliability map $C \in [0.0, 1.0]^{H \times W}$.
- **Connected Components**: Morphological closing and contour analysis with minimum area $150\text{ px}$.

### 3. YOLO26 Content Detection
- **Input**: BGR Image scaled to $640\text{ px}$ letterbox
- **Confidence Threshold**: $0.25$
- **IoU Threshold**: $0.45$

### 4. InsightFace (Buffalo_L)
- **Detection**: RetinFace / SCRFD (`det_10g.onnx`) with $0.50$ score threshold
- **Landmarking**: 5-point facial landmarks
- **Attribute Analysis**: `genderage.onnx`
