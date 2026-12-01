# DeepShield AI (Forensic Vision v4.0.0)

> **Explainable AI-Powered Deepfake Detection and Media Verification Platform**

**DeepShield AI (Forensic Vision)** is a full-stack, hardware-conscious media forensics platform engineered to evaluate images and videos for synthetic generation, facial deepfakes, and pixel-level splicing. Designed around an ensemble committee of specialized deep learning models, spectral wavelet analysis, a Random Forest meta-classifier, and the **Global Authentic Veto**, the system delivers explainable verification results within a strict **4 GB GPU VRAM** consumer hardware budget.

---

## Key Features

- **Multi-Modal Media Verification:** Supports static imagery (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`) and multi-frame video streams (`.mp4`, `.mov`, `.avi`, `.mkv`) with magic-byte validation and scannability quality gates.
- **Committee of Forensic Specialists:** Combines object context triage (`YOLO26m` / `YOLOv8m`), facial landmark alignment (`InsightFace`), spatial CNN synthesis detection (`EfficientNet-B2`), spectral frequency analysis (`2D Haar Wavelet DWT`), facial warping forensics (`GenD`), and pixel noiseprint localization (`TruFor`).
- **Global Authentic Veto:** Arbitrates between local patch-level anomalies and whole-scene camera physics to eliminate false positives on authentic broadcast TV anchors, studio lighting, and compressed webcam feeds.
- **Spatial-Frequency Compression Resilience:** Fuses spatial CNN logits with wavelet high-frequency energy ratios to preserve detection accuracy under H.264/H.265 and social-media compression.
- **Random Forest Meta-Classifier Fusion:** Aggregates 6 orthogonal forensic signals into calibrated posterior verdicts (`Authentic`, `Suspicious`, `Manipulated`).
- **Explainable AI (XAI) Dashboard:** Interactive Grad-CAM overlays, TruFor pixel anomaly heatmaps, bounding boxes, and downloadable per-model audit trails.
- **4 GB VRAM Sequential Execution:** Deterministic `Load -> Infer -> Offload -> Empty CUDA Cache` orchestration keeps peak GPU VRAM under `1.5 GB`.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend UI** | React 18, TypeScript, Vite, Tailwind-inspired CSS, Lucide React |
| **Backend API** | Python 3.11–3.13, FastAPI, Uvicorn, Pydantic v2, OpenCV, Pillow, NumPy |
| **ML & Forensics Core** | PyTorch, Ultralytics YOLO, InsightFace (`buffalo_l`), EfficientNet-B2 (`timm`), GenD (CLIP-based), TruFor (`Noiseprint++`), scikit-learn (Random Forest), OpenCLIP |
| **Testing & DevOps** | Pytest, Node.js Test Runner, Docker & Docker Compose |

---

## Project Folder Structure

```text
forensic-vision/
├── backend/
│   ├── app/
│   │   ├── analyzers/           # Content, Forensic, Local & Video analyzer coordinators
│   │   ├── api/                 # FastAPI routes (/health, /api/analyze/image, /api/analyze/video)
│   │   ├── core/                # Config, auth, rate limiter, audit logging, cleanup
│   │   ├── explainability/      # Grad-CAM overlay generation
│   │   ├── features/            # Spectral DCT & wavelet feature extractors
│   │   ├── fusion/              # EvidenceFusionEngine, MetaFusionClassifier & score calibrators
│   │   ├── models/              # Model adapters (YOLO, InsightFace, EfficientNet, GenD, TruFor)
│   │   ├── monitoring/          # Async inference logging & telemetry
│   │   ├── schemas/             # Pydantic request/response schemas
│   │   ├── services/            # Image, video & media quality validation services
│   │   └── main.py              # FastAPI application entrypoint
│   ├── evaluation/              # Benchmark manifests, scripts, diagrams, screenshots & reports
│   ├── models/                  # Fine-tuned fusion heads (weights excluded from Git)
│   ├── scripts/                 # Automation, training & report generation utilities
│   ├── tests/                   # Pytest unit & integration test suites
│   ├── .env.example             # Backend environment template
│   ├── Dockerfile               # Backend container configuration
│   └── requirements.txt         # Python dependencies
├── docs/                        # Architecture, security, deployment & model registry docs
├── frontend/
│   ├── public/                  # Static assets & demo results
│   ├── src/
│   │   ├── components/          # Uploader, Preview, VerdictCard, DashboardSections
│   │   ├── pages/               # Main investigator Dashboard
│   │   ├── services/            # Backend API connector
│   │   ├── types/               # TypeScript response interfaces
│   │   └── utils/               # Verdict mapping & formatting utilities
│   ├── tests/                   # Frontend UI & verdict mapping tests
│   ├── Dockerfile               # Frontend container configuration
│   ├── package.json             # Node dependencies & scripts
│   └── vite.config.ts           # Vite & API proxy configuration
├── models/                      # Local model weights directory (excluded from Git via .gitignore)
├── uploads/                     # Runtime upload staging (excluded from Git)
├── results/                     # Runtime heatmap/overlay outputs (excluded from Git)
├── .env.example                 # Root environment configuration template
├── .gitignore                   # Git exclusion rules (venvs, secrets, models, datasets)
├── docker-compose.yml           # Multi-container orchestration
└── README.md                    # Project documentation
```

---

## Installation & Setup

### Prerequisites
- **Python 3.11 – 3.13**
- **Node.js 18+ & npm**
- **FFmpeg** (recommended for extended video codec support)
- **Git**

### 1. Clone the Repository
```bash
git clone https://github.com/KaranThind-Z/forensic-vision.git
cd forensic-vision
```

### 2. Environment Configuration
Copy the example environment templates and adjust settings for your hardware (`cpu`, `cuda`, or `auto`):
```powershell
Copy-Item .env.example .env
Copy-Item backend\.env.example backend\.env
```
> **Security Note:** Never commit `.env` files, API tokens, or credentials. Both `.env` and `backend/.env` are excluded in `.gitignore`.

### 3. Backend Setup & Dependencies
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Model Weights Placement
Large pretrained weights (>50 MB) are excluded from GitHub and must be placed inside `models/` (see [docs/model_registry.md](docs/model_registry.md)):
- `models/yolo/yolo26m.pt` / `yolov8m.pt`
- `models/insightface/buffalo_l/`
- `models/forensic/efficientnet_b2_dfds.pth`
- `models/forensic/trufor.pth.tar`

### 5. Frontend Setup & Dependencies
```powershell
cd ..\frontend
npm install
```

---

## How to Run the Application

### Option A: Local Development (Recommended on Windows)

1. **Start the FastAPI Backend (Terminal 1):**
   ```powershell
   cd backend
   .\.venv\Scripts\Activate.ps1
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --timeout-keep-alive 600 --timeout-graceful-shutdown 60
   ```
   - API Health Check: `http://127.0.0.1:8000/api/health/live`
   - Swagger API Docs: `http://127.0.0.1:8000/docs`

2. **Start the React + Vite Frontend (Terminal 2):**
   ```powershell
   cd frontend
   npm run dev
   ```
   - Web Application UI: `http://localhost:5173/`

### Option B: Docker Compose
```bash
docker compose up --build
```

### Running Tests
- **Backend Tests:**
  ```powershell
  cd backend
  .\.venv\Scripts\Activate.ps1
  pytest -v
  ```
- **Frontend Tests:**
  ```powershell
  cd frontend
  npm test
  ```

---

## Screenshots

| Main Forensic Dashboard | Deepfake Analysis & Heatmaps |
| :---: | :---: |
| ![Main Dashboard](backend/evaluation/assets/screenshots/screenshot_dashboard_main.png) | ![Deepfake Analysis](backend/evaluation/assets/screenshots/screenshot_analysis_deepfake.png) |

| Zero-Face AI Detection (TruFor + DWT) | Global Authentic Veto (Studio/Webcam) |
| :---: | :---: |
| ![AI Object Detection](backend/evaluation/assets/screenshots/screenshot_ai_elephant.png) | ![Authentic Veto](backend/evaluation/assets/screenshots/screenshot_veto_webcam.png) |

---

## Future Improvements

- **Audio-Visual Lip-Sync Forensics:** Integrate phoneme-to-viseme mismatch detection (`AVSCNet` / `LipForensics`) to catch AI voice cloning and dubbed video deepfakes.
- **Next-Gen Video Diffusion Detection:** Dedicated temporal consistency heads targeting Sora, Veo, and Runway Gen-3/Gen-4 video synthesis models.
- **Browser Extension & Mobile Client:** One-click client-side media verification directly inside web browsers and messaging workflows.
- **Cryptographic Report Notarization:** Optional tamper-evident signing of forensic audit JSON reports for legal chain-of-custody verification.
