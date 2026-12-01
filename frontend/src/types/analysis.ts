export type MediaType = 'image' | 'video';

export type AuthenticityClassification =
  | 'LIKELY_AUTHENTIC'
  | 'LIKELY_AI_GENERATED'
  | 'LIKELY_MANIPULATED'
  | 'UNKNOWN_SYNTHESIS'
  | 'INDETERMINATE'
  | 'UNSCANNABLE'
  | 'PENDING_ANALYSIS'
  | 'PENDING_FORENSIC_ANALYSIS'
  | 'FORENSIC_ANALYSIS_UNAVAILABLE';


export interface QualityMetrics {
  variance?: number;
  brightness?: number;
  blur_score?: number;
  is_effectively_black?: boolean;
  is_effectively_white?: boolean;
  has_meaningful_content: boolean;
  unscannable_reason?: string;
  unscannable_reason_code?: string;
  compression_tier?: 'PRISTINE' | 'MILD' | 'HEAVY' | string;
  estimated_jpeg_quality?: number | null;
}


export interface MediaMetadata {
  filename: string;
  file_size_bytes: number;
  media_type: MediaType;
  format?: string;
  width?: number;
  height?: number;
  channels?: number;
  fps?: number;
  frame_count?: number;
  duration_seconds?: number;
  codec?: string;
  quality_metrics?: QualityMetrics;
}

export interface DetectionItem {
  id: number;
  class_name: string;
  class_id: number;
  category: string; // 'person' | 'animal' | 'vehicle' | 'object'
  confidence: number;
  bbox: [number, number, number, number];
  face_detected?: boolean | null;
  associated_face_id?: number | null;
  attributes?: Record<string, any>;
  is_weak_detection?: boolean | null;
}

export interface FaceItem {
  face_id: number;
  confidence: number;
  bbox: [number, number, number, number];
  approximate_age?: number | null;
  age_confidence?: number | null;
  appearance_based_gender_estimate?: string | null;
  gender_confidence?: number | null;
  gender_abstention?: boolean | null;
  gender_ensemble_agreement?: boolean | null;
  associated_person_id?: number | null;
  face_quality?: number | null;
  attributes?: Record<string, any>;
}

export interface ManipulatedObjectItem {
  id?: number | null;
  label: string;
  bbox: [number, number, number, number];
  confidence?: number | null;
  manipulation_coverage: number;
  status: 'LIKELY MANIPULATED' | 'POSSIBLY MANIPULATED' | 'NO EVIDENCE OF MANIPULATION' | string;
  attributes?: Record<string, any>;
}

export interface FrameDetection {
  frame_index: number;
  timestamp_sec: number;
  detections: DetectionItem[];
  faces: FaceItem[];
}

export interface EvidenceItem {
  module: string;
  description: string;
  severity: 'info' | 'warning' | 'anomalous';
  score?: number;
  details?: Record<string, any>;
}

export interface SuspiciousRegion {
  region_id: number;
  bbox: [number, number, number, number];
  area_pixels: number;
  mean_manipulation_score: number;
  peak_manipulation_score: number;
  evidence_level: 'HIGH' | 'MODERATE' | 'LOW';
  notes?: string | null;
}

export interface SubjectForensicAssociation {
  subject_id: number;
  category: string;
  class_name: string;
  overlap_percentage: number;
  overlap_area_pixels: number;
  local_evidence_level: 'HIGH' | 'MODERATE' | 'LOW' | 'NONE';
  interpretation: string;
}

export interface LocalForensicArtifacts {
  heatmap_url?: string | null;
  overlay_url?: string | null;
  mask_url?: string | null;
  reliability_url?: string | null;
}

export interface LocalForensicResult {
  available: boolean;
  status: 'SUCCESS' | 'MODEL_UNAVAILABLE' | 'ERROR' | 'NOT_PERFORMED';
  model_name: string;
  model_version: string;
  forgery_detection_score?: number | null;
  integrity_score?: number | null;
  mean_manipulation_score?: number | null;
  max_manipulation_score?: number | null;
  reliability_score?: number | null;
  reliability_tier: 'HIGH' | 'MEDIUM' | 'LOW';
  suspicious_regions: SuspiciousRegion[];
  subject_associations: SubjectForensicAssociation[];
  artifacts?: LocalForensicArtifacts | null;
  scope: string; // 'LOCAL_MANIPULATION_LOCALIZATION'
  processing_time_ms?: number | null;
  notes: string[];
  details?: Record<string, any>;
}

export interface GlobalForensicResult {
  available: boolean;
  model_name: string;
  model_version: string;
  classification: AuthenticityClassification;
  synthetic_probability: number;
  authentic_probability: number;
  raw_score?: number | null;
  confidence: number;
  reliability: string; // 'HIGH' | 'MEDIUM' | 'LOW'
  scope: string; // 'WHOLE_IMAGE'
  processing_time_ms?: number | null;
  notes: string[];
  details?: Record<string, any>;
}

export interface VideoFrameForensic {
  frame_index: number;
  timestamp_sec: number;
  width: number;
  height: number;
  scannable: boolean;
  status: 'SUCCESS' | 'ANALYSIS_ERROR' | 'SKIPPED';
  detections: DetectionItem[];
  faces: FaceItem[];
  global_forensics?: GlobalForensicResult | null;
  local_forensics?: LocalForensicResult | null;
  suspicious_regions: SuspiciousRegion[];
  anomaly_pixel_coverage_pct: number;
  peak_local_evidence?: number | null;
  reliability_tier: 'HIGH' | 'MEDIUM' | 'LOW';
  is_suspicious_frame: boolean;
  error_message?: string | null;
  artifacts?: LocalForensicArtifacts | null;
}

export interface SubjectTrack {
  track_id: number;
  category: string;
  class_name: string;
  first_seen_timestamp: number;
  last_seen_timestamp: number;
  frames_visible: number;
  total_sampled_frames: number;
  average_confidence: number;
  face_detected_count: number;
  demographic_summary?: Record<string, any> | null;
  anomaly_overlap_frames: number;
  anomaly_overlap_pct: number;
  interpretation: string;
}

export interface TimelinePoint {
  frame_index: number;
  timestamp_sec: number;
  global_synthetic_score?: number | null;
  forgery_detection_score?: number | null;
  local_forgery_score?: number | null;
  local_integrity_score?: number | null;
  peak_local_evidence?: number | null;
  anomaly_pixel_coverage_pct?: number | null;
  status: 'NORMAL' | 'ANOMALY' | 'UNAVAILABLE';
  description: string;
}

export interface TemporalForensicResult {
  available: boolean;
  status: 'SUCCESS' | 'INSUFFICIENT_FRAMES' | 'ERROR' | 'NOT_PERFORMED';
  total_sampled_frames: number;
  analyzed_frames: number;
  failed_frames: number;
  sampling_rate_fps: number;
  global_temporal_mean?: number | null;
  global_temporal_median?: number | null;
  global_temporal_max?: number | null;
  global_temporal_min?: number | null;
  global_suspicious_frame_count: number;
  global_suspicious_frame_pct: number;
  local_temporal_mean_forgery_score?: number | null;
  local_temporal_median_forgery_score?: number | null;
  local_temporal_max_forgery_score?: number | null;
  local_temporal_mean_integrity?: number | null;
  local_temporal_median_integrity?: number | null;
  local_temporal_max_integrity?: number | null;
  local_median_peak_evidence?: number | null;
  local_max_peak_evidence?: number | null;
  local_mean_pixel_coverage_pct?: number | null;
  local_max_pixel_coverage_pct?: number | null;
  local_suspicious_frame_count: number;
  local_suspicious_frame_pct: number;
  temporal_consistency: 'STABLE' | 'CHANGING' | 'INTERMITTENT' | 'INSUFFICIENT_DATA';
  anomaly_behavior: 'PERSISTENT' | 'INTERMITTENT' | 'TRANSIENT' | 'NONE';
  timeline: TimelinePoint[];
  subject_tracks: SubjectTrack[];
  frames: VideoFrameForensic[];
  representative_frame_urls: string[];
  scope: string;
  processing_time_ms?: number | null;
  notes: string[];
  details?: Record<string, any>;
}

export interface DecisionFactor {
  source: string;
  finding: string;
  influence: 'positive' | 'negative' | 'neutral';
}

export interface GlobalEvidenceSummary {
  synthetic_score?: number | null;
  classification?: string | null;
  strength: 'NONE' | 'WEAK' | 'MODERATE' | 'STRONG';
  reliability: string;
  available: boolean;
}

export interface LocalEvidenceSummary {
  forgery_detection_score?: number | null;
  integrity_score?: number | null;
  peak_local_evidence?: number | null;
  mean_local_evidence?: number | null;
  suspicious_pixel_coverage?: number | null;
  suspicious_region_count: number;
  strength: 'NO_LOCAL_ANOMALY' | 'WEAK_LOCAL_ANOMALY' | 'MODERATE_LOCAL_ANOMALY' | 'STRONG_LOCAL_ANOMALY';
  reliability: string;
  available: boolean;
}

export interface FrequencyEvidenceSummary {
  frequency_score?: number | null;
  calibrated_score?: number | null;
  grid_artifact_detected: boolean;
  spectral_bands?: Record<string, number> | null;
  strength: 'NONE' | 'WEAK' | 'MODERATE' | 'STRONG';
  reliability: string;
  available: boolean;
}

export interface FrequencyForensicResult {
  available: boolean;
  status: 'SUCCESS' | 'MODEL_UNAVAILABLE' | 'ERROR' | 'NOT_PERFORMED';
  model_name: string;
  model_version: string;
  frequency_score: number;
  calibrated_score?: number | null;
  classification?: AuthenticityClassification | null;
  confidence: number;
  reliability: 'HIGH' | 'MEDIUM' | 'LOW' | string;
  grid_artifact_detected: boolean;
  spectral_bands?: Record<string, number> | null;
  processing_time_ms?: number | null;
  notes: string[];
  details?: Record<string, any>;
}

export interface TemporalEvidenceSummary {
  suspicious_frame_percentage?: number | null;
  global_temporal_mean?: number | null;
  global_temporal_median?: number | null;
  local_temporal_mean?: number | null;
  local_temporal_median?: number | null;
  persistent_anomaly: boolean;
  intermittent_anomaly: boolean;
  transient_anomaly: boolean;
  temporal_consistency: string;
  valid_frame_percentage: number;
  available: boolean;
}

export interface SubjectEvidenceSummary {
  subject_count: number;
  subject_types: string[];
  detection_confidence_mean?: number | null;
  face_visibility_count: number;
  anomaly_overlap_count: number;
  track_persistence_summary?: string | null;
}

export interface QualityEvidenceSummary {
  scannable: boolean;
  resolution?: string | null;
  blur?: number | null;
  brightness?: number | null;
  information_content: boolean;
  valid_frame_ratio?: number | null;
  status: 'GOOD' | 'LIMITED' | 'POOR' | 'UNSCANNABLE';
  compression_tier?: string | null;
  compression_profile?: Record<string, number> | null;
  estimated_jpeg_quality?: number | null;
}


export interface FeatureContribution {
  feature_name: string;
  contribution_weight: number;
  raw_value: number;
}

export interface FinalAssessmentReport {
  final_assessment: AuthenticityClassification;
  confidence_level: 'LOW' | 'MEDIUM' | 'HIGH' | 'NOT_APPLICABLE';
  agreement_state: 'STRONG_AGREEMENT' | 'PARTIAL_AGREEMENT' | 'CONFLICTING' | 'INSUFFICIENT';
  decision_factors: DecisionFactor[];
  explanation: string[];
  global_evidence: GlobalEvidenceSummary;
  local_evidence: LocalEvidenceSummary;
  frequency_evidence?: FrequencyEvidenceSummary | null;
  temporal_evidence?: TemporalEvidenceSummary | null;
  subject_evidence: SubjectEvidenceSummary;
  quality: QualityEvidenceSummary;
  warnings: string[];
  limitations: string[];
  artifact_urls: Record<string, string>;
  fusion_mode?: string;
  meta_fusion_version?: string | null;
  meta_fusion_confidence?: number | null;
  top_3_feature_contributions?: FeatureContribution[] | null;
  ood_status?: 'normal' | 'unknown_synthesis' | string | null;
  ood_distance?: number | null;
  ood_threshold?: number | null;
  ood_trigger?: boolean;
  ood_override_applied?: boolean;
  ood_override_reason?: string | null;
  localization_override_applied?: boolean;
  localization_override_details?: string | null;
  trufor_safety_override_applied?: boolean;
  global_authentic_veto_applied?: boolean;
  global_authentic_veto_details?: string | null;
}

export interface AnalysisResponse {
  status: 'success' | 'error';
  media_type: MediaType;
  scannable: boolean;
  classification: AuthenticityClassification;
  message: string;
  metadata: MediaMetadata;
  detections: DetectionItem[];
  weak_detections?: DetectionItem[] | null;
  faces: FaceItem[];
  annotated_image_url?: string | null;
  video_frames?: FrameDetection[] | null;
  forensics?: GlobalForensicResult | null;
  local_forensics?: LocalForensicResult | null;
  frequency_forensics?: FrequencyForensicResult | null;
  temporal_forensics?: TemporalForensicResult | null;
  tracks?: SubjectTrack[] | null;
  assessment?: FinalAssessmentReport | null;
  evidence: EvidenceItem[];
  processing_time_ms?: number;
  gradcam_url?: string | null;
  localization_mask_url?: string | null;
  manipulated_objects?: ManipulatedObjectItem[] | null;
  detector_contributions?: Record<string, number> | null;
  fusion_mode?: string;
  ood_status?: 'normal' | 'unknown_synthesis' | null;
  ood_distance?: number | null;
  ood_threshold?: number | null;
  ood_trigger?: boolean;
  ood_override_applied?: boolean;
  ood_override_reason?: string | null;
  localization_override_applied?: boolean;
  localization_override_details?: string | null;
  trufor_safety_override_applied?: boolean;
  global_authentic_veto_applied?: boolean;
  global_authentic_veto_details?: string | null;
  unscannable_reason_code?: string;
}


export type ErrorCode =
  | 'INVALID_FILE'
  | 'UNSUPPORTED_MEDIA'
  | 'FILE_TOO_LARGE'
  | 'MEDIA_CORRUPTED'
  | 'UNSCANNABLE'
  | 'ANALYSIS_BUSY'
  | 'ANALYSIS_TIMEOUT'
  | 'MODEL_UNAVAILABLE'
  | 'ANALYSIS_ERROR'
  | 'NOT_FOUND';

export interface APIErrorDetails {
  code: ErrorCode | string;
  message: string;
  analysis_id?: string | null;
  retryable: boolean;
  details?: Record<string, any>;
}

export interface APIErrorEnvelope {
  error: APIErrorDetails;
}

export type HealthStatus = 'HEALTHY' | 'DEGRADED' | 'UNAVAILABLE' | string;

export interface HealthResponse {
  status: HealthStatus;
  app_name: string;
  version: string;
  environment: string;
  models_status: Record<string, any>;
  storage_status?: Record<string, any>;
  univfd_probe_ok?: boolean;
  trufor_reliability_ok?: boolean;
  ftcn_calibration_ok?: boolean;
  frequency_detector_ok?: boolean;
  active_weight_profile?: Record<string, any>;
  meta_fusion_loaded?: boolean;
  meta_fusion_cv_auc?: number | null;
  meta_fusion_features_count?: number;
  fusion_mode?: 'meta' | 'heuristic_fallback' | string;
  meta_heldout_auc?: number | null;
  leakage_audit_passed?: boolean;
}




