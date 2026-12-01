from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class GroundTruthClass(str, Enum):
    AUTHENTIC = "AUTHENTIC"
    MANIPULATED = "MANIPULATED"
    AI_GENERATED = "AI_GENERATED"


class ManipulationType(str, Enum):
    NONE = "none"
    FACE_SWAP = "face_swap"
    SPLICING = "splicing"
    COPY_MOVE = "copy_move"
    INPAINTING = "inpainting"
    FULL_SYNTHETIC = "full_synthetic"
    EXPRESSION_REENACTMENT = "expression_reenactment"
    OTHER = "other"


class FailureMechanism(str, Enum):
    MECH_COMPRESSION_ATTENUATION = "MECH_COMPRESSION_ATTENUATION"
    MECH_GLOBAL_EMBEDDING_DILUTION = "MECH_GLOBAL_EMBEDDING_DILUTION"
    MECH_EDGE_TEXTURE_FALSE_ALARM = "MECH_EDGE_TEXTURE_FALSE_ALARM"
    MECH_FACE_DETECTION_MISS = "MECH_FACE_DETECTION_MISS"
    MECH_TRANSIENT_GLITCH = "MECH_TRANSIENT_GLITCH"
    MECH_UNKNOWN = "MECH_UNKNOWN"


PROHIBITED_PREDICTION_FIELDS = {
    "prediction",
    "predictions",
    "predicted_label",
    "final_verdict",
    "verdict",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "f1_score",
    "roc_auc",
    "pr_auc",
    "synthetic_probability",
    "forgery_score",
}


class ManifestEntry(BaseModel):
    sample_id: str = Field(..., description="Unique sample identifier across the benchmark")
    file_path: str = Field(..., description="Relative or absolute path to media file on disk")
    media_type: str = Field(..., description="'image' or 'video'")
    ground_truth: GroundTruthClass = Field(..., description="Ground-truth classification: AUTHENTIC, MANIPULATED, or AI_GENERATED")
    manipulation_type: ManipulationType = Field(ManipulationType.NONE, description="Specific manipulation subtype")
    generator_family: Optional[str] = Field(None, description="Source model/software, e.g. Midjourney_v6, DeepFaceLab")
    resolution: Optional[str] = Field(None, description="Image/video resolution, e.g. 1920x1080")
    compression_quality: Optional[str] = Field(None, description="Compression profile, e.g. raw, c23, c40, jpeg_q35")
    dataset_source: Optional[str] = Field(None, description="Dataset name, e.g. FaceForensics++, Celeb-DF, FFHQ")
    split: Optional[str] = Field("test", description="Evaluation split: test, val, stress_test")
    parent_sample_id: Optional[str] = Field(None, description="Identifier of the source sample if this is a derived compression variant")
    sha256_hash: Optional[str] = Field(None, description="Precomputed SHA-256 hash of the media file")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary custom attributes")

    @field_validator("ground_truth", mode="before")
    @classmethod
    def normalize_ground_truth(cls, v: Any) -> Any:
        if isinstance(v, str):
            v_clean = v.strip().upper()
            if v_clean in ("AUTHENTIC", "REAL", "PRISTINE"):
                return GroundTruthClass.AUTHENTIC
            if v_clean in ("MANIPULATED", "FAKE", "FORGED", "TAMPERED"):
                return GroundTruthClass.MANIPULATED
            if v_clean in ("AI_GENERATED", "SYNTHETIC", "GENERATED"):
                return GroundTruthClass.AI_GENERATED
        return v

    @field_validator("media_type", mode="before")
    @classmethod
    def normalize_media_type(cls, v: Any) -> Any:
        if isinstance(v, str):
            v_clean = v.strip().lower()
            if v_clean in ("image", "img", "photo"):
                return "image"
            if v_clean in ("video", "vid", "mp4"):
                return "video"
            return v_clean
        return v

    @field_validator("manipulation_type", mode="before")
    @classmethod
    def normalize_manipulation_type(cls, v: Any) -> Any:
        if isinstance(v, str):
            v_clean = v.strip().lower()
            for m in ManipulationType:
                if m.value == v_clean:
                    return m
        return v


class BenchmarkManifest(BaseModel):
    manifest_name: str = Field("Benchmark Manifest", description="Descriptive name of the benchmark manifest")
    manifest_version: str = Field("1.0.0", description="Manifest format version")
    description: Optional[str] = Field(None, description="Notes on origin, collection protocol, and licensing")
    dataset_source: Optional[str] = Field(None, description="Dataset name, e.g. FaceForensics++, Celeb-DF")
    dataset_version: Optional[str] = Field(None, description="Dataset version, e.g. v2.1, 2024-Release")
    acquisition_date: Optional[str] = Field(None, description="Date dataset was obtained/indexed (YYYY-MM-DD)")
    entries: List[ManifestEntry] = Field(default_factory=list, description="List of manifest entries")


class ManifestValidationReport(BaseModel):
    is_valid: bool = Field(True, description="Whether manifest passes all validation integrity checks")
    total_entries: int = 0
    errors: List[str] = Field(default_factory=list, description="Fatal integrity errors preventing execution")
    warnings: List[str] = Field(default_factory=list, description="Non-fatal warnings (e.g. missing optional fields)")
    duplicate_sample_ids: List[str] = Field(default_factory=list)
    duplicate_file_paths: List[str] = Field(default_factory=list)
    missing_files: List[str] = Field(default_factory=list)
    hash_collisions: List[str] = Field(default_factory=list, description="Identical file hashes appearing in conflicting ground-truth classes")
    prohibited_fields_detected: List[str] = Field(default_factory=list, description="Predictions/metrics wrongfully included in manifest")
    empty_manifest_status: Optional[str] = Field(None, description="Status for empty manifests")
    dataset_breakdown: Dict[str, int] = Field(default_factory=dict)
    ground_truth_breakdown: Dict[str, int] = Field(default_factory=dict)
    media_type_breakdown: Dict[str, int] = Field(default_factory=dict)


class EvaluationRawRecord(BaseModel):
    sample_id: str
    ground_truth: str
    media_type: str
    manipulation_type: str
    generator_family: Optional[str] = None
    resolution: Optional[str] = None
    compression_quality: Optional[str] = None
    dataset_source: Optional[str] = None
    status: str = Field("SUCCESS", description="SUCCESS, ERROR, or UNSCANNABLE")
    error_message: Optional[str] = None

    # UnivFD Global Forensics
    univfd_available: bool = False
    univfd_synthetic_probability: Optional[float] = None
    univfd_raw_logit: Optional[float] = None
    univfd_classification: Optional[str] = None
    univfd_reliability: Optional[str] = None

    # TruFor Local Forensics
    trufor_available: bool = False
    trufor_forgery_detection_score: Optional[float] = None
    trufor_peak_local_evidence: Optional[float] = None
    trufor_mean_local_evidence: Optional[float] = None
    trufor_reliability_score: Optional[float] = None
    trufor_reliability_tier: Optional[str] = None
    trufor_suspicious_region_count: int = 0
    trufor_suspicious_pixel_coverage: Optional[float] = None

    # Subject & Face Analysis
    subject_person_count: int = 0
    subject_face_count: int = 0
    subject_max_anomaly_overlap_pct: Optional[float] = None

    # Video Temporal Forensics
    video_total_sampled_frames: Optional[int] = None
    video_valid_frames: Optional[int] = None
    video_suspicious_frame_pct: Optional[float] = None
    video_temporal_consistency: Optional[str] = None
    video_anomaly_behavior: Optional[str] = None
    video_persistent_anomaly: Optional[bool] = None

    # Evidence Fusion Final Verdict
    fusion_rule_triggered: Optional[str] = None
    final_verdict: Optional[str] = None
    final_confidence: Optional[str] = None
    final_agreement_state: Optional[str] = None
    quality_status: Optional[str] = None

    processing_time_ms: Optional[float] = None


class BinaryMetrics(BaseModel):
    task_name: str
    total_samples: int = 0
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    specificity: Optional[float] = None
    f1_score: Optional[float] = None
    false_positive_rate: Optional[float] = None
    false_negative_rate: Optional[float] = None
    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None


class ClassMetrics(BaseModel):
    class_name: str
    support: int
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None


class MultiClassMetrics(BaseModel):
    total_samples: int = 0
    overall_accuracy: Optional[float] = None
    macro_f1: Optional[float] = None
    weighted_f1: Optional[float] = None
    per_class_metrics: Dict[str, ClassMetrics] = Field(default_factory=dict)
    indeterminate_count: int = 0
    unscannable_count: int = 0


class ThresholdSweepPoint(BaseModel):
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    tpr: float
    fpr: float
    precision: float
    recall: float
    f1: float


class ConfusionMatrixData(BaseModel):
    labels: List[str]
    matrix: Dict[str, Dict[str, int]]
    total_samples: int


class ConfidenceTierMetrics(BaseModel):
    confidence_tier: str
    sample_count: int
    correct_count: int
    incorrect_count: int
    indeterminate_count: int
    empirical_accuracy: Optional[float] = None


class FailureCaseRecord(BaseModel):
    sample_id: str
    ground_truth: str
    final_verdict: str
    failure_type: str = Field(..., description="FALSE_POSITIVE, FALSE_NEGATIVE, or UNEXPECTED_INDETERMINATE")
    failure_mechanism: FailureMechanism = Field(FailureMechanism.MECH_UNKNOWN)
    mechanism_notes: Optional[str] = None
    univfd_synthetic_prob: Optional[float] = None
    trufor_forgery_score: Optional[float] = None
    trufor_peak_evidence: Optional[float] = None
    trufor_reliability: Optional[str] = None
    subject_overlap_pct: Optional[float] = None
    video_persistence: Optional[bool] = None
    fusion_rule_triggered: Optional[str] = None
    quality_status: Optional[str] = None
    resolution: Optional[str] = None


class ModelIsolationSummary(BaseModel):
    univfd_alone: Optional[BinaryMetrics] = None
    trufor_alone: Optional[BinaryMetrics] = None
    temporal_alone: Optional[BinaryMetrics] = None
    fused_system: Optional[MultiClassMetrics] = None
