from enum import Enum
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field


class MediaType(str, Enum):
    IMAGE = "image"
    VIDEO = "video"


class AuthenticityClassification(str, Enum):
    LIKELY_AUTHENTIC = "LIKELY_AUTHENTIC"
    LIKELY_AI_GENERATED = "LIKELY_AI_GENERATED"
    LIKELY_MANIPULATED = "LIKELY_MANIPULATED"
    UNKNOWN_SYNTHESIS = "UNKNOWN_SYNTHESIS"
    INDETERMINATE = "INDETERMINATE"
    UNSCANNABLE = "UNSCANNABLE"
    PENDING_ANALYSIS = "PENDING_ANALYSIS"
    PENDING_FORENSIC_ANALYSIS = "PENDING_FORENSIC_ANALYSIS"
    FORENSIC_ANALYSIS_UNAVAILABLE = "FORENSIC_ANALYSIS_UNAVAILABLE"



class QualityMetrics(BaseModel):
    variance: Optional[float] = Field(None, description="Laplacian or pixel variance across the media")
    brightness: Optional[float] = Field(None, description="Average pixel brightness (0-255)")
    blur_score: Optional[float] = Field(None, description="Variance of the Laplacian blur score")
    is_effectively_black: Optional[bool] = Field(None, description="Flag if frame/image is near zero intensity")
    is_effectively_white: Optional[bool] = Field(None, description="Flag if frame/image is saturated white")
    has_meaningful_content: bool = Field(True, description="Whether visual entropy/structure meets threshold")
    unscannable_reason: Optional[str] = Field(None, description="Human readable explanation if unscannable")
    unscannable_reason_code: Optional[str] = Field(None, description="Standardized machine-readable rejection code")
    compression_tier: Optional[str] = Field(None, description="Compression tier: PRISTINE, MILD, HEAVY")
    estimated_jpeg_quality: Optional[int] = Field(None, description="Estimated JPEG quality factor (1-100)")



class MediaMetadata(BaseModel):
    filename: str
    file_size_bytes: int
    media_type: MediaType
    format: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    channels: Optional[int] = None
    fps: Optional[float] = None
    frame_count: Optional[int] = None
    duration_seconds: Optional[float] = None
    codec: Optional[str] = None
    quality_metrics: Optional[QualityMetrics] = None
    preprocessed_resolution: Optional[str] = Field(None, description="Preprocessed resolution for forensics if resized, e.g. 1024x576")


class DetectionItem(BaseModel):
    id: int = Field(..., description="Unique detection sequence ID in image/frame")
    class_name: str = Field(..., description="Detected class label (e.g. person, car, dog)")
    class_id: int = Field(..., description="Model class index")
    category: str = Field(..., description="High-level category: person, animal, vehicle, object")
    confidence: float = Field(..., description="Detection confidence score (0.0 - 1.0)")
    bbox: List[float] = Field(..., description="[x1, y1, x2, y2] bounding coordinates in original pixels")
    face_detected: Optional[bool] = Field(None, description="Whether a visible face was detected on this person")
    associated_face_id: Optional[int] = Field(None, description="ID of associated face if detected")
    attributes: Dict[str, Any] = Field(default_factory=dict)
    is_weak_detection: Optional[bool] = Field(False, description="Whether detection falls in weak confidence tier (0.10 - 0.25)")


class FaceItem(BaseModel):
    face_id: int = Field(..., description="Unique face sequence ID in image/frame")
    confidence: float = Field(..., description="Face detection confidence score")
    bbox: List[float] = Field(..., description="[x1, y1, x2, y2] face box in original pixels")
    approximate_age: Optional[float] = Field(None, description="Approximate age estimate")
    age_confidence: Optional[float] = Field(None, description="Age estimate confidence if available (0-1)")
    appearance_based_gender_estimate: Optional[str] = Field(
        None, description="Appearance-based gender estimate (strictly appearance-based, not biological fact)"
    )
    gender_confidence: Optional[float] = Field(None, description="Gender estimate confidence if available (0-1)")
    gender_abstention: Optional[bool] = Field(False, description="Whether demographics are suppressed due to low confidence (<0.70)")
    gender_ensemble_agreement: Optional[bool] = Field(None, description="Whether primary and secondary classifiers agreed on gender")
    associated_person_id: Optional[int] = Field(None, description="Associated person detection ID")
    face_quality: Optional[float] = Field(None, description="Estimated face quality/visibility metric")
    is_fallback: Optional[bool] = Field(False, description="Whether face was detected via fallback detector (YuNet)")
    landmarks: Optional[List[List[float]]] = Field(None, description="5 facial landmarks [[x, y], ...]")
    multicrop_scores: Optional[Dict[str, float]] = Field(None, description="Multi-crop GenD detection scores")
    localized_reenactment: Optional[bool] = Field(False, description="Flag indicating localized facial reenactment detected")
    attributes: Dict[str, Any] = Field(default_factory=dict)


class ManipulatedObjectItem(BaseModel):
    id: Optional[int] = Field(None, description="Unique detection sequence ID if matched with YOLO object")
    label: str = Field(..., description="Detected object label (e.g. person, face, cell phone)")
    bbox: List[int] = Field(..., description="[x1, y1, x2, y2] bounding coordinates in original pixels")
    confidence: Optional[float] = Field(None, description="Object detection confidence score (0.0 - 1.0)")
    manipulation_coverage: float = Field(..., description="Percentage of bounding box area covered by manipulation mask (0.0 - 1.0)")
    status: str = Field(..., description="'LIKELY MANIPULATED', 'POSSIBLY MANIPULATED', or 'NO EVIDENCE OF MANIPULATION'")
    attributes: Dict[str, Any] = Field(default_factory=dict)
    frames_with_high_coverage: Optional[int] = Field(None, description="Count of video frames with manipulation coverage > 0.70")
    mean_coverage: Optional[float] = Field(None, description="Mean manipulation coverage across sampled video frames")


class FrameDetection(BaseModel):
    frame_index: int = Field(..., description="Zero-indexed frame number in video")
    timestamp_sec: float = Field(..., description="Timestamp in seconds from video start")
    detections: List[DetectionItem] = Field(default_factory=list)
    weak_detections: List[DetectionItem] = Field(default_factory=list, description="Secondary low-confidence detections (0.10 - 0.25)")
    faces: List[FaceItem] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    module: str
    description: str
    severity: str = Field("info", description="info, warning, anomalous")
    score: Optional[float] = None
    details: Dict[str, Any] = Field(default_factory=dict)


class GlobalForensicResult(BaseModel):
    available: bool = Field(True, description="Whether global forensic model was available and executed")
    model_name: str = Field("UnivFD", description="Forensic detector model name")
    model_version: str = Field("1.0.0", description="Checkpoint and architecture identifier")
    classification: AuthenticityClassification = Field(..., description="Authenticity verdict for whole image")
    synthetic_probability: float = Field(..., description="Probability / likelihood image is AI-generated (0.0 - 1.0)")
    authentic_probability: float = Field(..., description="Probability / likelihood image is authentic (0.0 - 1.0)")
    raw_score: Optional[float] = Field(None, description="Uncalibrated logit or raw linear head output")
    confidence: float = Field(..., description="Confidence magnitude of classification")
    reliability: str = Field("MEDIUM", description="Confidence tier: HIGH, MEDIUM, LOW")
    scope: str = Field("WHOLE_IMAGE", description="Scope of forensic assessment: WHOLE_IMAGE")
    processing_time_ms: Optional[float] = None
    notes: List[str] = Field(default_factory=list)
    details: Dict[str, Any] = Field(default_factory=dict)


class SuspiciousRegion(BaseModel):
    region_id: int = Field(..., description="Unique index of suspicious region")
    bbox: List[int] = Field(..., description="[x, y, w, h] bounding rectangle in original image pixels")
    area_pixels: int = Field(..., description="Pixel area of suspicious region")
    mean_manipulation_score: float = Field(..., description="Mean manipulation evidence score within region (0.0 - 1.0)")
    peak_manipulation_score: float = Field(..., description="Peak manipulation evidence score within region (0.0 - 1.0)")
    evidence_level: str = Field(..., description="HIGH, MODERATE, or LOW manipulation evidence")
    notes: Optional[str] = Field(None, description="Descriptive notes on the anomaly region")


class SubjectForensicAssociation(BaseModel):
    subject_id: int = Field(..., description="Detection sequence ID from content analysis")
    category: str = Field(..., description="Subject category: person, animal, vehicle, object")
    class_name: str = Field(..., description="Class name of detected subject")
    overlap_percentage: float = Field(..., description="Percentage of subject area overlapping anomaly regions (0.0 - 100.0%)")
    overlap_area_pixels: int = Field(..., description="Absolute pixel area of overlap")
    local_evidence_level: str = Field(..., description="Local manipulation evidence severity: HIGH, MODERATE, LOW, NONE")
    interpretation: str = Field(..., description="Cautious scientific interpretation (e.g. 'Forensic anomaly overlaps this detected subject')")


class LocalForensicArtifacts(BaseModel):
    heatmap_url: Optional[str] = Field(None, description="URL path to rendered localization heatmap")
    overlay_url: Optional[str] = Field(None, description="URL path to alpha-blended heatmap overlay")
    mask_url: Optional[str] = Field(None, description="URL path to thresholded binary anomaly mask")
    reliability_url: Optional[str] = Field(None, description="URL path to localization reliability map")


class LocalForensicResult(BaseModel):
    available: bool = Field(True, description="Whether local forensic model was available and executed")
    status: str = Field("SUCCESS", description="SUCCESS, MODEL_UNAVAILABLE, ERROR, or NOT_PERFORMED")
    model_name: str = Field("TruFor", description="Local forensic localization model name")
    model_version: str = Field("CVPR2023", description="Model architecture/version identifier")
    forgery_detection_score: Optional[float] = Field(None, description="Whole-image forgery/tampering detection score (0.0 - 1.0)")
    integrity_score: Optional[float] = Field(None, description="Deprecated alias for forgery_detection_score")
    mean_manipulation_score: Optional[float] = Field(None, description="Average manipulation evidence across image (0.0 - 1.0)")
    max_manipulation_score: Optional[float] = Field(None, description="Peak manipulation evidence score across image (0.0 - 1.0)")
    peak_local_evidence: Optional[float] = Field(None, description="Peak manipulation evidence score across image (0.0 - 1.0)")
    reliability_score: Optional[float] = Field(None, description="Average localization reliability confidence (0.0 - 1.0)")
    reliability_tier: str = Field("MEDIUM", description="Confidence tier: HIGH, MEDIUM, LOW")
    suspicious_regions: List[SuspiciousRegion] = Field(default_factory=list, description="Extracted suspicious anomaly regions")
    subject_associations: List[SubjectForensicAssociation] = Field(default_factory=list, description="Association with detected subjects")
    artifacts: Optional[LocalForensicArtifacts] = Field(None, description="Paths/URLs to generated visual artifacts")
    scope: str = Field("LOCAL_MANIPULATION_LOCALIZATION", description="Scope of assessment: LOCAL_MANIPULATION_LOCALIZATION")
    processing_time_ms: Optional[float] = None
    notes: List[str] = Field(default_factory=list)
    details: Dict[str, Any] = Field(default_factory=dict)


class FrequencyForensicResult(BaseModel):
    available: bool = Field(True, description="Whether frequency forensic model was available and executed")
    status: str = Field("SUCCESS", description="SUCCESS, MODEL_UNAVAILABLE, ERROR, or NOT_PERFORMED")
    model_name: str = Field("FrequencyForensics", description="Frequency forensic detector model name")
    model_version: str = Field("1.0.0", description="Checkpoint and architecture identifier")
    frequency_score: float = Field(..., description="Raw frequency anomaly score (0.0 - 1.0)")
    calibrated_score: Optional[float] = Field(None, description="Platt-scaled frequency score (0.0 - 1.0)")
    classification: Optional[AuthenticityClassification] = Field(None, description="Authenticity verdict from frequency analysis")
    confidence: float = Field(..., description="Confidence magnitude of frequency classification")
    reliability: str = Field("HIGH", description="Confidence tier: HIGH, MEDIUM, LOW")
    grid_artifact_detected: bool = Field(False, description="Whether periodic 8x8 DCT grid upsampling artifacts detected")
    spectral_bands: Optional[Dict[str, float]] = Field(None, description="Energy distribution across Low, Mid, High DCT bands")
    processing_time_ms: Optional[float] = None
    notes: List[str] = Field(default_factory=list)
    details: Dict[str, Any] = Field(default_factory=dict)


class VideoFrameForensic(BaseModel):
    frame_index: int = Field(..., description="Zero-indexed frame number in video")
    timestamp_sec: float = Field(..., description="Timestamp in seconds from video start")
    width: int = Field(..., description="Frame pixel width")
    height: int = Field(..., description="Frame pixel height")
    scannable: bool = Field(True, description="Whether frame passed scannability check")
    status: str = Field("SUCCESS", description="SUCCESS, ANALYSIS_ERROR, or SKIPPED")
    detections: List[DetectionItem] = Field(default_factory=list, description="Detected objects in frame")
    faces: List[FaceItem] = Field(default_factory=list, description="Detected faces in frame")
    global_forensics: Optional[GlobalForensicResult] = Field(None, description="Global UnivFD synthetic evaluation for frame")
    local_forensics: Optional[LocalForensicResult] = Field(None, description="Local TruFor manipulation evaluation for frame")
    frequency_forensics: Optional[FrequencyForensicResult] = Field(None, description="Frequency forensic evaluation for frame")
    suspicious_regions: List[SuspiciousRegion] = Field(default_factory=list, description="Suspicious localized regions in frame")
    anomaly_pixel_coverage_pct: float = Field(0.0, description="Percentage of frame area flagged as anomalous (0-100%)")
    peak_local_evidence: Optional[float] = Field(None, description="Peak manipulation evidence score in frame (0.0-1.0)")
    reliability_tier: str = Field("MEDIUM", description="Confidence tier: HIGH, MEDIUM, LOW")
    is_suspicious_frame: bool = Field(False, description="Flag indicating if frame exhibits strong anomaly evidence")
    error_message: Optional[str] = Field(None, description="Isolated error message if frame inference failed")
    artifacts: Optional[LocalForensicArtifacts] = Field(None, description="Visual artifacts if generated for this frame")


class SubjectTrack(BaseModel):
    track_id: int = Field(..., description="Unique track identifier across the video")
    category: str = Field(..., description="Subject category: person, animal, vehicle, object")
    class_name: str = Field(..., description="Detected class label")
    first_seen_timestamp: float = Field(..., description="Timestamp of first appearance in seconds")
    last_seen_timestamp: float = Field(..., description="Timestamp of last appearance in seconds")
    frames_visible: int = Field(..., description="Number of sampled frames where subject was detected")
    total_sampled_frames: int = Field(..., description="Total analyzed sampled frames in video")
    average_confidence: float = Field(..., description="Mean detection confidence score across visible frames")
    face_detected_count: int = Field(0, description="Number of frames where a visible face was detected")
    demographic_summary: Optional[Dict[str, Any]] = Field(
        None, description="Summary of appearance-based gender and approximate age estimates without sensitive attributes"
    )
    anomaly_overlap_frames: int = Field(0, description="Number of frames where forensic anomalies overlapped this subject")
    anomaly_overlap_pct: float = Field(0.0, description="Percentage of visible frames with forensic anomaly overlap")
    interpretation: str = Field(
        ..., description="Cautious scientific interpretation (e.g. 'Forensic anomaly overlaps this tracked subject in 3/5 frames')"
    )


class TimelinePoint(BaseModel):
    frame_index: int = Field(..., description="Frame index number")
    timestamp_sec: float = Field(..., description="Timestamp in seconds")
    global_synthetic_score: Optional[float] = Field(None, description="UnivFD synthetic probability for this timestamp")
    forgery_detection_score: Optional[float] = Field(None, description="TruFor global forgery score for this timestamp")
    local_forgery_score: Optional[float] = Field(None, description="TruFor local anomaly score for this timestamp")
    local_integrity_score: Optional[float] = Field(None, description="Deprecated alias for TruFor score")
    peak_local_evidence: Optional[float] = Field(None, description="Peak local anomaly evidence (0.0-1.0)")
    anomaly_pixel_coverage_pct: Optional[float] = Field(None, description="Pixel coverage of anomalous regions (0-100%)")
    status: str = Field("NORMAL", description="Status indicator: NORMAL, ANOMALY, UNAVAILABLE")
    description: str = Field(..., description="Concise timestamp observation note")


class TemporalForensicResult(BaseModel):
    available: bool = Field(True, description="Whether temporal forensic analysis was available and executed")
    status: str = Field("SUCCESS", description="SUCCESS, INSUFFICIENT_FRAMES, ERROR, or NOT_PERFORMED")
    total_sampled_frames: int = Field(..., description="Total frames sampled from video")
    analyzed_frames: int = Field(..., description="Count of successfully analyzed frames")
    failed_frames: int = Field(0, description="Count of frames with isolated errors")
    sampling_rate_fps: float = Field(..., description="Configured frame sampling rate (~1.0 FPS)")
    global_temporal_mean: Optional[float] = Field(None, description="Mean whole-image synthetic score across frames (0.0-1.0)")
    global_temporal_median: Optional[float] = Field(None, description="Median whole-image synthetic score across frames (0.0-1.0)")
    global_temporal_max: Optional[float] = Field(None, description="Peak whole-image synthetic score across frames (0.0-1.0)")
    global_temporal_min: Optional[float] = Field(None, description="Minimum whole-image synthetic score across frames (0.0-1.0)")
    global_suspicious_frame_count: int = Field(0, description="Number of frames with UnivFD score >= 0.65")
    global_suspicious_frame_pct: float = Field(0.0, description="Percentage of frames with high synthetic likelihood")
    local_temporal_mean_forgery_score: Optional[float] = Field(None, description="Mean TruFor global forgery detection score across frames")
    local_temporal_median_forgery_score: Optional[float] = Field(None, description="Median TruFor global forgery detection score across frames")
    local_temporal_max_forgery_score: Optional[float] = Field(None, description="Peak TruFor global forgery detection score across frames")
    local_temporal_mean_integrity: Optional[float] = Field(None, description="Deprecated alias for local_temporal_mean_forgery_score")
    local_temporal_median_integrity: Optional[float] = Field(None, description="Deprecated alias for local_temporal_median_forgery_score")
    local_temporal_max_integrity: Optional[float] = Field(None, description="Deprecated alias for local_temporal_max_forgery_score")
    local_median_peak_evidence: Optional[float] = Field(None, description="Median of peak local manipulation evidence across frames")
    local_max_peak_evidence: Optional[float] = Field(None, description="Maximum peak local manipulation evidence across entire video")
    local_mean_pixel_coverage_pct: Optional[float] = Field(None, description="Mean anomaly pixel coverage across analyzed frames")
    local_max_pixel_coverage_pct: Optional[float] = Field(None, description="Peak anomaly pixel coverage in any single frame")
    local_suspicious_frame_count: int = Field(0, description="Number of frames with local anomaly evidence >= 0.65")
    local_suspicious_frame_pct: float = Field(0.0, description="Percentage of frames exhibiting localized manipulation anomalies")
    temporal_consistency: str = Field("STABLE", description="Temporal trajectory: STABLE, CHANGING, INTERMITTENT, INSUFFICIENT_DATA")
    anomaly_behavior: str = Field("NONE", description="Anomaly classification: PERSISTENT, INTERMITTENT, TRANSIENT, NONE")
    timeline: List[TimelinePoint] = Field(default_factory=list, description="Structured chronological evidence timeline")
    subject_tracks: List[SubjectTrack] = Field(default_factory=list, description="Temporal subject tracking records")
    frames: List[VideoFrameForensic] = Field(default_factory=list, description="Detailed per-frame evidence records")
    representative_frame_urls: List[str] = Field(default_factory=list, description="URLs to visual inspection artifacts for key frames")
    manipulated_objects: List[ManipulatedObjectItem] = Field(default_factory=list, description="Object-level manipulation identification findings across video")
    scope: str = Field("VIDEO_TEMPORAL_FORENSICS", description="Scope of assessment")
    processing_time_ms: Optional[float] = None
    notes: List[str] = Field(default_factory=list)
    details: Dict[str, Any] = Field(default_factory=dict)


# Type alias for backwards compatibility
ForensicsReport = GlobalForensicResult


# =========================================================================
# PHASE 6: EXPLAINABLE EVIDENCE FUSION & FINAL ASSESSMENT SCHEMAS
# =========================================================================

class EvidenceStrength(str, Enum):
    NONE = "NONE"
    WEAK = "WEAK"
    MODERATE = "MODERATE"
    STRONG = "STRONG"


class LocalAnomalyStrength(str, Enum):
    NO_LOCAL_ANOMALY = "NO_LOCAL_ANOMALY"
    WEAK_LOCAL_ANOMALY = "WEAK_LOCAL_ANOMALY"
    MODERATE_LOCAL_ANOMALY = "MODERATE_LOCAL_ANOMALY"
    STRONG_LOCAL_ANOMALY = "STRONG_LOCAL_ANOMALY"


class ConfidenceLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class AgreementState(str, Enum):
    STRONG_AGREEMENT = "STRONG_AGREEMENT"
    PARTIAL_AGREEMENT = "PARTIAL_AGREEMENT"
    CONFLICTING = "CONFLICTING"
    INSUFFICIENT = "INSUFFICIENT"


class QualityStatus(str, Enum):
    GOOD = "GOOD"
    LIMITED = "LIMITED"
    POOR = "POOR"
    UNSCANNABLE = "UNSCANNABLE"


class ErrorCode(str, Enum):
    INVALID_FILE = "INVALID_FILE"
    UNSUPPORTED_MEDIA = "UNSUPPORTED_MEDIA"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    MEDIA_CORRUPTED = "MEDIA_CORRUPTED"
    UNSCANNABLE = "UNSCANNABLE"
    ANALYSIS_BUSY = "ANALYSIS_BUSY"
    ANALYSIS_TIMEOUT = "ANALYSIS_TIMEOUT"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    ANALYSIS_ERROR = "ANALYSIS_ERROR"
    NOT_FOUND = "NOT_FOUND"


class APIErrorDetails(BaseModel):
    code: str = Field(..., description="Standardized error code")
    message: str = Field(..., description="Human-readable explanation of error")
    analysis_id: Optional[str] = Field(None, description="Unique analysis tracking ID if applicable")
    retryable: bool = Field(False, description="Whether the request may succeed if retried")
    details: Optional[Dict[str, Any]] = Field(None, description="Optional diagnostic details")


class APIErrorEnvelope(BaseModel):
    error: APIErrorDetails


class DecisionFactor(BaseModel):
    source: str = Field(..., description="Evidence source: UnivFD, TruFor, Temporal, Quality, Subjects")
    finding: str = Field(..., description="Observed finding description")
    influence: str = Field("neutral", description="Directional influence on assessment: positive, negative, neutral")


class GlobalEvidenceSummary(BaseModel):
    synthetic_score: Optional[float] = Field(None, description="UnivFD whole-image synthetic probability (0.0-1.0)")
    classification: Optional[str] = Field(None, description="LIKELY_AI_GENERATED, LIKELY_AUTHENTIC, INDETERMINATE")
    strength: EvidenceStrength = Field(EvidenceStrength.NONE, description="NONE, WEAK, MODERATE, STRONG")
    reliability: str = Field("MEDIUM", description="Confidence tier: HIGH, MEDIUM, LOW")
    available: bool = Field(True, description="Whether global forensic evidence was available")


class LocalEvidenceSummary(BaseModel):
    forgery_detection_score: Optional[float] = Field(None, description="TruFor pooled image forgery detection score (0.0-1.0)")
    integrity_score: Optional[float] = Field(None, description="Deprecated alias for forgery_detection_score")
    peak_local_evidence: Optional[float] = Field(None, description="Peak pixel manipulation evidence (0.0-1.0)")
    mean_local_evidence: Optional[float] = Field(None, description="Mean pixel manipulation evidence across image")
    suspicious_pixel_coverage: Optional[float] = Field(None, description="Percentage of image area with suspicious anomalies")
    suspicious_region_count: int = Field(0, description="Count of extracted suspicious anomaly components")
    strength: LocalAnomalyStrength = Field(LocalAnomalyStrength.NO_LOCAL_ANOMALY, description="NO_LOCAL_ANOMALY, WEAK_LOCAL_ANOMALY, MODERATE_LOCAL_ANOMALY, STRONG_LOCAL_ANOMALY")
    reliability: str = Field("MEDIUM", description="Confidence tier: HIGH, MEDIUM, LOW")
    available: bool = Field(True, description="Whether local forensic evidence was available")


class FrequencyEvidenceSummary(BaseModel):
    frequency_score: Optional[float] = Field(None, description="Frequency forensic anomaly score (0.0-1.0)")
    calibrated_score: Optional[float] = Field(None, description="Calibrated probability of frequency manipulation")
    grid_artifact_detected: bool = Field(False, description="Whether periodic 8x8 DCT grid upsampling artifacts detected")
    spectral_bands: Optional[Dict[str, float]] = Field(None, description="Low, Mid, High band DCT energy ratios")
    strength: EvidenceStrength = Field(EvidenceStrength.NONE, description="NONE, WEAK, MODERATE, STRONG")
    reliability: str = Field("HIGH", description="Confidence tier: HIGH, MEDIUM, LOW")
    available: bool = Field(True, description="Whether frequency forensic evidence was available")


class TemporalEvidenceSummary(BaseModel):
    suspicious_frame_percentage: Optional[float] = Field(None, description="Percentage of sampled frames with suspicious anomaly")
    global_temporal_mean: Optional[float] = Field(None, description="Mean global synthetic score across frames")
    global_temporal_median: Optional[float] = Field(None, description="Median global synthetic score across frames")
    local_temporal_mean: Optional[float] = Field(None, description="Mean local peak evidence across frames")
    local_temporal_median: Optional[float] = Field(None, description="Median local peak evidence across frames")
    persistent_anomaly: bool = Field(False, description="Whether anomaly spans multiple consecutive frames")
    intermittent_anomaly: bool = Field(False, description="Whether anomaly appears non-consecutively")
    transient_anomaly: bool = Field(False, description="Whether anomaly is isolated to a single frame")
    temporal_consistency: str = Field("STABLE", description="STABLE, CHANGING, INTERMITTENT, INSUFFICIENT_DATA")
    valid_frame_percentage: float = Field(100.0, description="Percentage of sampled frames successfully analyzed")
    available: bool = Field(True, description="Whether temporal forensic evidence was available")


class SubjectEvidenceSummary(BaseModel):
    subject_count: int = Field(0, description="Total detected objects/subjects")
    subject_types: List[str] = Field(default_factory=list, description="Unique subject category labels detected")
    detection_confidence_mean: Optional[float] = Field(None, description="Average object detection confidence")
    face_visibility_count: int = Field(0, description="Count of detected visible faces")
    anomaly_overlap_count: int = Field(0, description="Count of subjects overlapping localized forensic anomalies")
    track_persistence_summary: Optional[str] = Field(None, description="Summary of multi-frame subject tracking")


class QualityEvidenceSummary(BaseModel):
    scannable: bool = Field(True, description="Whether media passed all scannability checks")
    resolution: Optional[str] = Field(None, description="Resolution string (e.g. 1920x1080)")
    blur: Optional[float] = Field(None, description="Laplacian blur metric")
    brightness: Optional[float] = Field(None, description="Average pixel brightness (0-255)")
    information_content: bool = Field(True, description="Whether media has meaningful visual entropy")
    valid_frame_ratio: Optional[float] = Field(None, description="Ratio of valid frames to sampled frames")
    status: QualityStatus = Field(QualityStatus.GOOD, description="GOOD, LIMITED, POOR, UNSCANNABLE")
    compression_tier: Optional[str] = Field(None, description="Compression tier: PRISTINE, MILD, HEAVY")
    compression_profile: Optional[Dict[str, float]] = Field(None, description="Active fusion weights for this tier")



class FinalAssessmentReport(BaseModel):
    final_assessment: AuthenticityClassification = Field(..., description="LIKELY_AUTHENTIC, LIKELY_AI_GENERATED, LIKELY_MANIPULATED, INDETERMINATE, UNSCANNABLE")
    confidence_level: ConfidenceLevel = Field(..., description="Assessment confidence tier: LOW, MEDIUM, HIGH, NOT_APPLICABLE")
    agreement_state: AgreementState = Field(..., description="STRONG_AGREEMENT, PARTIAL_AGREEMENT, CONFLICTING, INSUFFICIENT")
    decision_factors: List[DecisionFactor] = Field(default_factory=list, description="Explainable audit trail of decision inputs")
    explanation: List[str] = Field(default_factory=list, description="Human-readable structured explanation points")
    global_evidence: GlobalEvidenceSummary
    local_evidence: LocalEvidenceSummary
    frequency_evidence: Optional[FrequencyEvidenceSummary] = None
    temporal_evidence: Optional[TemporalEvidenceSummary] = None
    subject_evidence: SubjectEvidenceSummary
    quality: QualityEvidenceSummary
    warnings: List[str] = Field(default_factory=list, description="Contextual warnings (e.g. conflicting signals)")
    limitations: List[str] = Field(default_factory=list, description="Scientific disclaimers and scope limitations")
    artifact_urls: Dict[str, str] = Field(default_factory=dict, description="URLs to visual inspection artifacts")
    fusion_mode: str = Field("simple_average_univfd_gend", description="Active fusion architecture")
    meta_fusion_version: Optional[str] = Field(None, deprecated=True, description="[DEPRECATED in Phase 42] Stacked Generalization Meta-Fusion Version")
    meta_classifier_version: Optional[str] = Field(None, deprecated=True, description="[DEPRECATED in Phase 42] Meta-classifier version")
    meta_fusion_confidence: Optional[float] = Field(None, description="Meta-classifier probability / confidence score")
    top_3_feature_contributions: List[Dict[str, Any]] = Field(default_factory=list, description="Top 3 feature contributions driving verdict")
    detector_contributions: Optional[Dict[str, float]] = Field(default_factory=dict, description="Per-sample relative detector contributions to verdict")
    ood_status: Optional[str] = Field("normal", description="'normal' or 'unknown_synthesis'")
    ood_distance: Optional[float] = Field(None, deprecated=True, description="[DEPRECATED in Phase 42] Mahalanobis distance to authentic training distribution")
    ood_threshold: Optional[float] = Field(None, deprecated=True, description="[DEPRECATED in Phase 42] Calibrated OOD safety threshold")
    ood_trigger: Optional[bool] = Field(False, deprecated=True, description="[DEPRECATED in Phase 42] Whether Mahalanobis distance exceeded threshold")
    ood_override_applied: Optional[bool] = Field(False, deprecated=True, description="[DEPRECATED in Phase 42] Whether OOD verdict override was triggered")
    ood_override_reason: Optional[str] = Field(None, deprecated=True, description="[DEPRECATED in Phase 42] Detailed explanation/reason for OOD gate decision or suppression")
    localization_override_applied: Optional[bool] = Field(False, description="Whether localization-backed verdict override was triggered")
    localization_override_details: Optional[str] = Field(None, description="Detailed explanation/finding for localization override")
    trufor_safety_override_applied: Optional[bool] = Field(False, description="Whether TruFor local forensic safety override was triggered")
    global_authentic_veto_applied: Optional[bool] = Field(False, description="Whether Global Authentic Veto suppressed local TruFor/localization override")
    global_authentic_veto_details: Optional[str] = Field(None, description="Detailed explanation for Global Authentic Veto")
    manipulated_objects: List[ManipulatedObjectItem] = Field(default_factory=list, description="Object-level manipulation identification findings")


class AnalysisResponse(BaseModel):
    status: str = Field("success", description="'success' or 'error'")
    media_type: MediaType
    scannable: bool
    classification: AuthenticityClassification
    message: str
    metadata: MediaMetadata
    detections: List[DetectionItem] = Field(default_factory=list)
    weak_detections: List[DetectionItem] = Field(default_factory=list, description="Secondary weak detections (0.10 - 0.25 confidence) for UI display only")
    faces: List[FaceItem] = Field(default_factory=list)
    annotated_image_url: Optional[str] = Field(None, description="URL path to access rendered annotated media")
    video_frames: Optional[List[FrameDetection]] = Field(None, description="Sampled frame detections for video (Phase 2)")
    forensics: Optional[GlobalForensicResult] = Field(None, description="Global whole-image forensic authenticity evaluation (Phase 3)")
    local_forensics: Optional[LocalForensicResult] = Field(None, description="Local pixel-level manipulation & forgery localization (Phase 4)")
    frequency_forensics: Optional[FrequencyForensicResult] = Field(None, description="Frequency-domain forensic artifact evaluation (Phase 14)")
    temporal_forensics: Optional[TemporalForensicResult] = Field(None, description="Video temporal forensic analysis and anomaly timeline (Phase 5)")
    tracks: Optional[List[SubjectTrack]] = Field(None, description="Tracked subjects across video frames (Phase 5)")
    assessment: Optional[FinalAssessmentReport] = Field(None, description="Comprehensive explainable evidence fusion assessment (Phase 6)")
    evidence: List[EvidenceItem] = Field(default_factory=list)
    processing_time_ms: Optional[float] = None
    preprocessed_resolution: Optional[str] = Field(None, description="Preprocessed resolution used for forensic feature extraction")
    gradcam_url: Optional[str] = Field(None, description="URL path to Grad-CAM heatmap overlay PNG")
    localization_mask_url: Optional[str] = Field(None, description="URL path to pixel-level manipulation localization mask overlay PNG")
    manipulated_objects: List[ManipulatedObjectItem] = Field(default_factory=list, description="Object-level manipulation identification findings")
    detector_contributions: Dict[str, float] = Field(default_factory=dict, description="Relative detector contributions to final meta-fusion verdict")
    fusion_mode: str = Field("simple_average_univfd_gend", description="Active fusion architecture")
    meta_classifier_version: Optional[str] = Field(None, deprecated=True, description="[DEPRECATED in Phase 42] Meta-classifier version")
    ood_status: str = Field("normal", description="'normal' or 'unknown_synthesis'")
    ood_distance: Optional[float] = Field(None, deprecated=True, description="[DEPRECATED in Phase 42] Mahalanobis distance to authentic training distribution")
    ood_threshold: Optional[float] = Field(None, deprecated=True, description="[DEPRECATED in Phase 42] Calibrated OOD safety threshold")
    ood_trigger: bool = Field(False, deprecated=True, description="[DEPRECATED in Phase 42] Whether Mahalanobis distance exceeded threshold")
    ood_override_applied: bool = Field(False, deprecated=True, description="[DEPRECATED in Phase 42] Whether OOD verdict override was applied")
    ood_override_reason: Optional[str] = Field(None, deprecated=True, description="[DEPRECATED in Phase 42] Detailed explanation/reason for OOD gate decision or suppression")
    localization_override_applied: bool = Field(False, description="Whether localization-backed verdict override was triggered")
    localization_override_details: Optional[str] = Field(None, description="Detailed explanation/finding for localization override")
    trufor_safety_override_applied: bool = Field(False, description="Whether TruFor local forensic safety override was triggered")
    global_authentic_veto_applied: bool = Field(False, description="Whether Global Authentic Veto suppressed local TruFor/localization override")
    global_authentic_veto_details: Optional[str] = Field(None, description="Detailed explanation for Global Authentic Veto")
    unscannable_reason_code: Optional[str] = Field(None, description="Standardized machine-readable rejection code")



class HealthState(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"


class HealthResponse(BaseModel):
    status: Union[HealthState, str] = Field(..., description="System health status: HEALTHY, DEGRADED, or UNAVAILABLE")
    app_name: str
    version: str
    environment: str
    models_status: Dict[str, Any]
    storage_status: Optional[Dict[str, Any]] = None
    univfd_probe_ok: bool = Field(True, description="Whether UnivFD linear probe checkpoint is loaded and valid")
    trufor_reliability_ok: bool = Field(True, description="Whether TruFor reliability gating is operational")
    ftcn_calibration_ok: bool = Field(True, description="Whether FTCN temporal min-max calibration is active")
    frequency_detector_ok: bool = Field(False, description="Whether Frequency detector checkpoint is loaded and operational")
    frequency_detector_loaded: bool = Field(False, description="Whether Frequency detector is loaded in memory")
    frequency_detector_disabled_reason: Optional[str] = Field("phase_15_leakage_audit", description="Reason if frequency detector is disabled")
    active_weight_profile: Optional[Dict[str, Any]] = Field(None, description="Active fusion weights and compression tiers")
    meta_fusion_loaded: bool = Field(True, description="Whether meta-fusion model is operational")
    meta_fusion_cv_auc: Optional[float] = Field(0.7000, description="CV AUC of meta-classifier on calibration split")
    meta_fusion_features_count: int = Field(5, description="Number of feature dimensions in meta-classifier")
    fusion_mode: str = Field("learned_meta_v3", description="Active production fusion mode: 'learned_meta_v3', 'meta', or 'heuristic_fallback'")
    meta_heldout_auc: Optional[float] = Field(None, description="Held-out FF++ C23 AUC of meta-classifier")
    leakage_audit_passed: bool = Field(True, description="Whether Phase 13 partition leakage audit passed")
    xception_loaded: bool = Field(True, description="Whether Xception detector is loaded")
    xception_sha256: Optional[str] = Field("dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47", description="SHA-256 hash of Xception checkpoint")
    meta_model_version: str = Field("learned_meta_v3", description="Version of learned meta-model")
    stress_test_status: str = Field("PASS", description="Stress test certification status: PASS, DEGRADED, or FAIL")
    stress_test_reason: Optional[str] = Field("Production stress testing verified: accuracy, compression/resolution robustness, calibration, and image/video latency all satisfy production SLAs.", description="Rationale for stress test status")
    stress_test_version: str = Field("phase_24", description="Version of stress test audit")
    image_latency_p95_sec: Optional[float] = Field(None, description="p95 single image latency in seconds")
    preprocessing_max_dim: Optional[int] = Field(1024, description="Max dimension for forensic image preprocessing")
    monitoring_status: str = Field("HEALTHY", description="Production monitoring status: HEALTHY, WARNING, or CRITICAL")
    active_alerts_count: int = Field(0, description="Count of active unacknowledged alerts")
    last_drift_check_utc: Optional[str] = Field(None, description="Timestamp of last drift evaluation")
    ood_adapter_active: bool = Field(True, description="Whether OOD zero-training probe/adapter is active")
    ood_adapter_auc: Optional[float] = Field(0.6320, description="OOD probe held-out AUC")
    auth_enabled: bool = Field(False, description="Whether API key authentication is enforced")
    rate_limit_enabled: bool = Field(True, description="Whether rate limiting middleware is active")
    audit_logging_enabled: bool = Field(True, description="Whether structured audit logging is active")
    deployment_version: str = Field("phase_28", description="Deployment phase release tag")
    video_analysis_timeout_seconds: Optional[float] = Field(900.0, description="Configured video analysis timeout in seconds")
    image_analysis_timeout_seconds: Optional[float] = Field(900.0, description="Configured image analysis timeout in seconds")
    video_fast_mode: Optional[bool] = Field(False, description="Whether fast video inference mode is enabled")






