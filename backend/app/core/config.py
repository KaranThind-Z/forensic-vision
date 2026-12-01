import os
from pathlib import Path
from typing import Dict, List, Optional, Union
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # App Settings
    APP_NAME: str = "Forensic Vision API"
    APP_ENV: str = "development"
    APP_DEBUG: bool = True
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    CORS_ORIGINS: Union[List[str], str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost",
        "http://127.0.0.1"
    ]

    # Storage Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent.parent
    UPLOAD_DIR: Path = BASE_DIR / "uploads"
    RESULTS_DIR: Path = BASE_DIR / "results"
    MODELS_DIR: Path = BASE_DIR / "models"

    # Production Resource Limits (Phase 7)
    MAX_IMAGE_SIZE_MB: int = 50
    MAX_IMAGE_UPLOAD_MB: int = 50
    MAX_VIDEO_SIZE_MB: int = 500
    MAX_VIDEO_UPLOAD_MB: int = 500
    MAX_IMAGE_PIXELS: int = 50_000_000  # 50 Megapixels max (Pillow decompression-bomb protection)
    MAX_IMAGE_DIMENSION: int = 10000     # 10,000px max width or height
    MAX_VIDEO_DURATION_SECONDS: float = 300.0  # 5 minutes maximum video length
    MAX_VIDEO_FRAMES: int = 15000        # 15,000 frames maximum
    MAX_ANALYSIS_FRAMES: int = 20
    ALLOWED_IMAGE_EXTENSIONS: List[str] = ["jpg", "jpeg", "png", "webp", "bmp"]
    ALLOWED_VIDEO_EXTENSIONS: List[str] = ["mp4", "mov", "avi", "mkv"]
    ALLOWED_ARTIFACT_NAMES: List[str] = [
        "heatmap.png", "overlay.png", "mask.png", "reliability.png", "gradcam.png", "gradcam_overlay.png",
        "localization_mask.png", "localization_overlay.png"
    ]


    # Concurrency & Rate Bounds (Phase 7)
    MAX_CONCURRENT_IMAGE_ANALYSES: int = 4
    MAX_CONCURRENT_VIDEO_ANALYSES: int = 2

    # Analysis Execution Timeouts (Phase 7, Phase 48d, Phase 51b, Phase 52)
    IMAGE_ANALYSIS_MAX_DURATION_SECONDS: float = 900.0  # 15-minute maximum execution timeout for image pipeline
    IMAGE_ANALYSIS_TIMEOUT_SECONDS: float = IMAGE_ANALYSIS_MAX_DURATION_SECONDS
    VIDEO_ANALYSIS_MAX_DURATION_SECONDS: float = 900.0  # 15-minute maximum execution timeout for video pipeline
    VIDEO_ANALYSIS_TIMEOUT_SECONDS: float = VIDEO_ANALYSIS_MAX_DURATION_SECONDS

    # Retention & Automated Cleanup (Phase 7)
    TEMP_FILE_RETENTION_HOURS: int = 24
    AUTO_CLEANUP_TEMP_FILES: bool = True

    # Scannability / Quality Thresholds (Calibrated in Phase 52)
    MIN_IMAGE_WIDTH: int = 128
    MIN_IMAGE_HEIGHT: int = 128
    MIN_VIDEO_WIDTH: int = 64
    MIN_VIDEO_HEIGHT: int = 64
    MIN_IMAGE_VARIANCE: float = 5.0
    BLUR_LAPLACIAN_THRESHOLD: float = 50.0
    BLACK_PIXEL_INTENSITY_THRESHOLD: float = 20.0
    WHITE_PIXEL_INTENSITY_THRESHOLD: float = 235.0
    MIN_VIDEO_DURATION_SEC: float = 0.1

    # Content Model Settings & Thresholds (Phase 2 & Phase 53)
    YOLO_MODEL_PATH: str = str(BASE_DIR / "models" / "yolo" / "yolo26m.pt")
    INSIGHTFACE_MODEL_PATH: str = str(BASE_DIR / "models" / "insightface" / "buffalo_l")
    DEVICE: str = "auto"  # "auto", "cuda", or "cpu"
    ENABLE_ML_ON_STARTUP: bool = True
    YOLO_CONFIDENCE_THRESHOLD: float = 0.15
    YOLO_WEAK_CONFIDENCE_THRESHOLD: float = 0.10
    YOLO_IOU_THRESHOLD: float = 0.70
    YOLO_MULTI_SCALE_ENABLED: bool = True
    FACE_CONFIDENCE_THRESHOLD: float = 0.25
    GENDER_ABSTENTION_THRESHOLD: float = 0.70
    GENDER_ENSEMBLE_ENABLED: bool = True
    GENDER_ENSEMBLE_MODEL_ID: str = "rizvandwiki/gender-classification"

    # Open-Vocabulary Detector Settings (Phase 53, Priority 2)
    OPEN_VOCAB_DETECTOR_ENABLED: bool = False
    OPEN_VOCAB_MODEL_ID: str = "google/owlvit-base-patch32"
    OPEN_VOCAB_CONFIDENCE_THRESHOLD: float = 0.15
    OPEN_VOCAB_IOU_THRESHOLD: float = 0.50
    OPEN_VOCAB_PROMPT_CLASSES: List[str] = [
        "person", "animal", "dog", "cat", "vehicle", "object", "cell phone", "bag", "food", "plant"
    ]

    # Video Sampling for Subject Detection
    VIDEO_SAMPLE_FPS: float = 1.0
    MAX_VIDEO_SAMPLED_FRAMES: int = 20

    # Global Forensic Authenticity Detector Settings (Phase 3 & Phase 34 Calibration -> EfficientNet-B2 Pivot)
    GLOBAL_FORENSIC_MODEL_NAME: str = "EfficientNet-B2"
    GLOBAL_FORENSIC_BACKBONE: str = "efficientnet_b2"
    GLOBAL_FORENSIC_WEIGHTS_PATH: str = str(BASE_DIR / "models" / "forensic" / "efficientnet_b2_dfds.pth")
    UNIVFD_TEMPERATURE: float = 0.6819  # Calibrated temperature scaling fitted on held-out dataset
    # Application Heuristic: Global Synthetic Score Thresholds (Not Scientifically Calibrated)
    HIGH_SYNTHETIC_THRESHOLD: float = 0.65  # Synthetic score >= 0.65 -> STRONG synthetic signal
    LOW_SYNTHETIC_THRESHOLD: float = 0.35   # Synthetic score <= 0.35 -> STRONG authentic signal
    FORENSIC_GLOBAL_AUTHENTIC_THRESHOLD: float = 0.35
    FORENSIC_GLOBAL_SYNTHETIC_THRESHOLD: float = 0.65

    # Local Forensic Manipulation & Localization Settings (Phase 4)
    LOCAL_FORENSIC_MODEL_NAME: str = "TruFor"
    LOCAL_FORENSIC_WEIGHTS_PATH: str = str(BASE_DIR / "models" / "forensic" / "trufor.pth.tar")
    # Application Heuristic: Local Manipulation Anomaly Thresholds
    LOCAL_FORENSIC_ANOMALY_THRESHOLD: float = 0.50  # Continuous score >= 0.50 considered suspicious anomaly
    LOCAL_FORENSIC_MIN_REGION_AREA: int = 150       # Minimum pixel area for connected suspicious component
    LOCAL_FORENSIC_HIGH_EVIDENCE_THRESHOLD: float = 0.65
    LOCAL_FORENSIC_OVERLAP_HIGH_THRESHOLD: float = 0.40  # 40% subject overlap = HIGH local evidence
    LOCAL_ANOMALY_WEAK_THRESHOLD: float = 0.40
    LOCAL_ANOMALY_MODERATE_THRESHOLD: float = 0.55
    LOCAL_ANOMALY_STRONG_THRESHOLD: float = 0.65
    LOCAL_ANOMALY_MIN_PIXEL_COVERAGE_STRONG: float = 0.005  # 0.5% of total image area

    # Video Temporal Forensic Settings (Phase 5 & 6)
    VIDEO_FORENSIC_SAMPLE_FPS: float = 1.0          # Frame sampling rate (~1 frame per sec)
    VIDEO_FORENSIC_MAX_FRAMES: int = 20             # Maximum sampled frames per video to bound inference
    VIDEO_FAST_MODE: bool = True                    # Fast inference mode: samples 8 frames instead of 20 (60% speedup)
    VIDEO_CASCADE_TRUFOR_SKIP_THRESHOLD: float = 0.0  # Cascade filter disabled (0.0): evaluate all sampled video frames with TruFor
    VIDEO_MIN_FRAMES_FOR_ANALYSIS: int = 2          # Minimum frames needed for temporal aggregation
    TEMPORAL_SUSPICIOUS_FRAME_RATIO: float = 0.30   # 30% frames anomalous for LIKELY_MANIPULATED verdict
    TEMPORAL_PERSISTENCE_MIN_CONSECUTIVE: int = 2   # Minimum consecutive anomalous frames for PERSISTENT behavior
    TEMPORAL_PERSISTENCE_MIN_FRAMES: int = 2
    CONFIDENCE_MIN_VALID_FRAME_RATIO: float = 0.60  # Minimum valid frame ratio for HIGH/MEDIUM confidence

    # Evidence Fusion Weight Profiles (Priority 0 & Priority 4)
    FUSION_WEIGHTS_IMAGE: Dict[str, float] = {"univfd": 0.20, "trufor": 0.30, "gend": 0.50}
    FUSION_WEIGHTS_VIDEO: Dict[str, float] = {"univfd": 0.15, "gend": 0.70, "ftcn": 0.15}
    NPR_ENABLED_FOR_VIDEO: bool = False
    NPR_ENABLED_FOR_COMPRESSED: bool = True
    NPR_MODEL_PATH: str = str(BASE_DIR / "models" / "forensic" / "npr_resnet50.pth")
    FTCN_CALIBRATION_LO: float = 0.50985
    FTCN_CALIBRATION_HI: float = 0.51007

    # Frequency-Domain Forensic Settings (Phase 14 / Disabled in Phase 15 Audit)
    FREQUENCY_DETECTOR_ENABLED: bool = False
    FREQUENCY_FORENSIC_MODEL_NAME: str = "FrequencyForensics"
    FREQUENCY_FORENSIC_WEIGHTS_PATH: str = str(BASE_DIR / "models" / "forensic" / "frequency_forensics.pth")
    FREQUENCY_WEIGHT_IMAGE: float = 0.25
    FREQUENCY_WEIGHT_VIDEO: float = 0.25

    # Phase 42 Simplified 2-Model Fusion Settings (Priority 1) & Phase 43 Gates
    FUSION_MODE: str = "simple_average_univfd_gend"
    FUSION_SIMPLE_THRESHOLD: float = 0.45  # Recalibrated midpoint for EfficientNet-B2 & rule-based ensemble
    FUSION_UNIVFD_THRESHOLD: float = 0.50  # Single-model threshold when GenD vote is suppressed
    FUSION_UNCERTAIN_THRESHOLD: Optional[float] = None
    USE_FINETUNED_HEAD: bool = True
    FUSION_HEAD_PATH: str = "models/forensic/fusion_head_v3.pkl"
    FUSION_HEAD_THRESHOLD: float = 0.50
    FUSION_HEAD_VIDEO_THRESHOLD: float = 0.50
    XCEPTION_ENABLED: bool = True
    XCEPTION_GRADCAM_ENABLED: bool = True
    XCEPTION_MODEL_PATH: str = str(BASE_DIR / "models" / "forensic" / "xception_ffpp_c23.pth")
    # Phase 59 Test-Time Augmentation (TTA) Settings
    # Disabled by default: accuracy improvement on benchmark is < 2.0 points (0.0 delta), with ~5x latency penalty
    TTA_ENABLED: bool = False
    TTA_VARIANTS_COUNT: int = 5
    TTA_MINIMAL_MODE: bool = False
    TTA_LATENCY_THRESHOLD_SECONDS: float = 30.0


    # Phase 25 Production Observability & Monitoring Settings
    MONITORING_DIR: Path = BASE_DIR / "backend" / "monitoring"
    MONITORING_LOGS_DIR: Path = MONITORING_DIR / "logs"
    MONITORING_METRICS_DIR: Path = MONITORING_DIR / "metrics"
    MONITORING_DRIFT_DIR: Path = MONITORING_DIR / "drift"
    MONITORING_ALERTS_DIR: Path = MONITORING_DIR / "alerts"
    MONITORING_FEEDBACK_DIR: Path = MONITORING_DIR / "feedback"
    MONITORING_RETENTION_DAYS: int = 30
    MONITORING_QUEUE_MAXSIZE: int = 10000
    MONITORING_FLUSH_INTERVAL_SECONDS: float = 5.0

    # Configurable Alert Thresholds (Phase 25)
    ALERT_PSI_THRESHOLD: float = 0.25
    ALERT_KS_D_THRESHOLD: float = 0.15
    ALERT_KS_P_THRESHOLD: float = 0.01
    ALERT_LATENCY_P95_THRESHOLD_SEC: float = 8.0
    ALERT_ERROR_RATE_THRESHOLD: float = 0.02
    ALERT_SCORE_MEAN_SHIFT_THRESHOLD: float = 0.10

    # Phase 27 OOD Adaptation & Gating Settings
    OOD_ADAPTER_ACTIVE: bool = True
    OOD_ADAPTER_AUC: float = 0.6320
    ALERT_OOD_PROBE_THRESHOLD: float = 0.70
    ALERT_OOD_FUSED_THRESHOLD: float = 0.50

    # Phase 32 / Phase 37 / Phase 39 CLIP Mahalanobis OOD Gate Settings
    CLIP_OOD_ENABLED: bool = True
    CLIP_OOD_DISTRIBUTION_PATH: str = str(BASE_DIR / "backend" / "evaluation" / "results" / "phase_37_ood_baseline_v2.npz")
    CLIP_OOD_MAHALANOBIS_THRESHOLD: float = 48.0

    # Phase 28 Production Deployment, Auth & Rate Limiting Settings
    AUTH_ENABLED: bool = False
    API_KEYS: Union[List[str], str] = ["fv-prod-key-default-2026", "fv-admin-key-2026"]
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_REQUESTS: int = 120
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    AUDIT_LOG_ENABLED: bool = True
    AUDIT_LOG_DIR: Path = BASE_DIR / "results" / "audit"

    # Phase 59 Test-Time Augmentation (TTA) Settings
    TTA_ENABLED: bool = False
    TTA_MINIMAL_MODE: bool = False
    TTA_LATENCY_THRESHOLD_SECONDS: float = 30.0

    # Phase 60: Multi-Crop Anatomical Facial Analysis Settings
    MULTICROP_ENABLED: bool = True
    MULTICROP_REENACTMENT_DELTA: float = 0.20


    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parent.parent.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            import json
            try:
                return json.loads(v)
            except Exception:
                return [i.strip() for i in v.split(",")]
        return v


settings = Settings()

# Ensure required directories exist
for folder in [
    settings.UPLOAD_DIR / "images",
    settings.UPLOAD_DIR / "videos",
    settings.UPLOAD_DIR / "temporary",
    settings.RESULTS_DIR,
    settings.RESULTS_DIR / "forensic",
    settings.RESULTS_DIR / "heatmaps",
    settings.MODELS_DIR / "yolo",

    settings.MODELS_DIR / "insightface",
    settings.MODELS_DIR / "forensic",
    settings.MODELS_DIR / "temporal",
    settings.MONITORING_LOGS_DIR,
    settings.MONITORING_METRICS_DIR,
    settings.MONITORING_DRIFT_DIR,
    settings.MONITORING_ALERTS_DIR,
    settings.MONITORING_FEEDBACK_DIR,
    settings.AUDIT_LOG_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)

