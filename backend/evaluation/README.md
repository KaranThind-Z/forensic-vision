# Phase 9 / 10: Forensic Accuracy & External Benchmark Evaluation

This module provides a strictly isolated, schema-enforced benchmarking framework for evaluating the production forensic detection pipeline against verified, externally supplied ground-truth datasets.

---

## 🔒 Absolute Production Code Freeze
- **Frozen Pipeline**: This module does NOT modify, retrain, fine-tune, replace, or reconfigure any production models (`YOLO26`, `InsightFace`, `UnivFD`, `TruFor`), video services (`video_service.py`), image services (`image_service.py`), or `EvidenceFusionEngine` decision logic.
- **Strict Isolation**: All metrics, threshold sweeps, ROC/PR curves, and confusion matrices are calculated strictly from outputs returned by the frozen production services.
- **Zero Fabrication**: If no genuine labelled dataset is present, the evaluation engine reports `"NO REAL BENCHMARK DATASET LOADED"` / `"Insufficient labelled benchmark data"` and refuses to generate fabricated accuracy statistics.

---

## 📁 Directory Structure
```
backend/evaluation/
├── README.md                      # Comprehensive benchmark documentation & external dataset guide
├── benchmark_schema.py            # Pydantic data contracts (Manifest, RawRecord, Metrics, Reports)
├── metrics.py                     # Statistical metric engines (Accuracy, F1, ROC-AUC, PR-AUC, Sweeps)
├── confusion_matrix.py            # Multi-class and binary confusion matrix builder
├── failure_analysis.py            # False Positive / False Negative extractor & taxonomy classifier
├── report_generator.py            # Markdown, JSON, and CSV benchmark report writers
├── benchmark_runner.py            # Orchestrator & CLI execution engine
├── manifests/                     # Directory for benchmark manifest files (.json / .csv)
│   ├── template_manifest.json     # Manifest schema template
│   └── external_dataset_template.json # Template for externally supplied datasets
└── results/                       # Output directory for generated benchmark runs
```

---

## 📖 External Dataset Onboarding Guide

### A. Where the Real Dataset Should Be Placed
Place externally supplied media files in a dedicated directory on disk (e.g. `backend/datasets/<dataset_name>/` or an external drive). Media can be organised in arbitrary subdirectories (e.g., `real/`, `manipulated/`, `c23/`, `raw/`).

### B. How to Create the Manifest
Manifests can be created in **JSON** or **CSV** format.
Place the manifest file in `backend/evaluation/manifests/<dataset_name>_manifest.json` (or `.csv`).

### C. Manifest Schema & Fields

#### Top-Level Manifest Object (JSON):
| Field | Type | Description |
| :--- | :--- | :--- |
| `manifest_name` | `string` | Human-readable name for the benchmark run |
| `manifest_version` | `string` | Version identifier (e.g. `"1.0.0"`) |
| `description` | `string` (opt) | Dataset origin, collection protocol, and licensing notes |
| `dataset_source` | `string` (opt) | Name of external dataset (e.g. `"FaceForensics++"`, `"Celeb-DF"`) |
| `dataset_version` | `string` (opt) | Dataset release version (e.g. `"v2.1"`) |
| `acquisition_date` | `string` (opt) | Date dataset was downloaded/indexed (`"YYYY-MM-DD"`) |
| `entries` | `list` | List of sample entries |

#### Sample Entry Fields:
| Field | Type | Required? | Description & Allowed Values |
| :--- | :--- | :--- | :--- |
| `sample_id` | `string` | **Required** | Unique, stable sample identifier across the benchmark. |
| `file_path` | `string` | **Required** | Relative or absolute path to the media file on disk. |
| `media_type` | `string` | **Required** | `"image"` or `"video"` (case-insensitive; aliases `img`/`photo` -> `image`, `vid`/`mp4` -> `video`). |
| `ground_truth` | `string` | **Required** | Authoritative dataset label: `"AUTHENTIC"` (or `"REAL"`, `"PRISTINE"`), `"MANIPULATED"` (or `"FAKE"`, `"FORGED"`), `"AI_GENERATED"` (or `"SYNTHETIC"`). |
| `manipulation_type` | `string` | Optional | Subtype: `"none"`, `"face_swap"`, `"splicing"`, `"copy_move"`, `"inpainting"`, `"full_synthetic"`, `"expression_reenactment"`, `"other"`. (Default: `"none"`) |
| `generator_family` | `string` | Optional | Source model/software, e.g. `"DeepFaceLab"`, `"Midjourney_v6"`, `"Adobe_Photoshop"`. |
| `resolution` | `string` | Optional | Media resolution, e.g. `"1920x1080"`, `"512x512"`. |
| `compression_quality` | `string` | Optional | Compression profile, e.g. `"raw"`, `"c23"`, `"c40"`, `"jpeg_q35"`. |
| `dataset_source` | `string` | Optional | Specific sub-dataset, e.g. `"FaceForensics++_Deepfakes"`. |
| `split` | `string` | Optional | Split identifier: `"test"`, `"val"`, `"stress_test"`. (Default: `"test"`) |
| `parent_sample_id` | `string` | Optional | Identifier of uncompressed source sample if this is a derived compression variant. |
| `sha256_hash` | `string` | Optional | Precomputed SHA-256 hash for fast cross-class leakage checking. |
| `metadata` | `object` | Optional | Custom dataset annotations (e.g. `{"source_id": "01", "target_id": "02"}`). |

### D. Accepted Label Semantics
Ground truth **MUST** come strictly from the external dataset's authoritative ground-truth annotations:
- **`AUTHENTIC`** (Accepted aliases: `REAL`, `PRISTINE`)
- **`MANIPULATED`** (Accepted aliases: `FAKE`, `FORGED`, `TAMPERED`)
- **`AI_GENERATED`** (Accepted aliases: `SYNTHETIC`, `GENERATED`)

### E. Accepted Media Types
- **`image`** (Supported formats: JPEG, PNG, WEBP, BMP, etc.)
- **`video`** (Supported formats: MP4, AVI, MOV, MKV, etc.)
*Unsupported media types (audio, documents, etc.) will cause manifest validation to fail.*

### F. Path Handling
- Paths may be written relative to the project workspace root (e.g. `backend/datasets/ff/001.mp4`) or as absolute disk paths.
- You can provide `--base-dir <PATH>` to anchor relative media paths.

### G. Data Leakage & Integrity Protection
The runner automatically verifies:
1. **Sample ID Uniqueness**: Flags duplicate `sample_id` entries.
2. **Path Uniqueness**: Flags identical file paths assigned to multiple entries.
3. **Missing File Detection**: Verifies that every referenced file exists on disk.
4. **Cross-Class Hash Collisions**: Computes SHA-256 hashes of all files to ensure identical media files do not appear with conflicting ground-truth classes.
5. **Prohibited Field Checks**: Prohibits prediction or metric fields inside the manifest.

### H. Prohibited Manifest Contents
**NEVER** place any of the following into the manifest:
- ❌ Model predictions (`prediction`, `final_verdict`, `verdict`, `predicted_label`)
- ❌ Evaluation scores or metrics (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `synthetic_probability`)
- ❌ Fabricated, assumed, or guessed labels
- ❌ Synthetic placeholder filenames

---

## 🚀 Execution Commands

### Step 1: Dry-Run / Manifest Validation Only (No Model Inference)
Always validate manifest integrity and verify data leakage protection before running any evaluations:
```powershell
cd e:\Uni,DF\forensic-vision\backend
.\.venv\Scripts\python.exe -m evaluation.benchmark_runner --manifest evaluation/manifests/your_dataset_manifest.json --validate-only
```

### Step 2: Full Benchmark Execution (Only After Real Labelled Dataset Is Supplied)
Once validated and media files are on disk, execute evaluation:
```powershell
cd e:\Uni,DF\forensic-vision\backend
.\.venv\Scripts\python.exe -m evaluation.benchmark_runner --manifest evaluation/manifests/your_dataset_manifest.json --output-dir evaluation/results
```

---

## 📊 Evaluation Outputs
Every completed benchmark run generates three timestamped artifacts:
1. `benchmark_report_<TIMESTAMP>.md`: Formatted Markdown report with confusion matrices, confidence tier calibration, model isolation breakdowns, ROC-AUC / PR-AUC curves, failure mechanisms, and scientific limitations.
2. `benchmark_summary_<TIMESTAMP>.json`: Machine-readable summary of all metrics and threshold sweep points.
3. `raw_evaluations_<TIMESTAMP>.csv`: Audit log of per-sample raw predictions, timing, and local/global forensic evidence.
