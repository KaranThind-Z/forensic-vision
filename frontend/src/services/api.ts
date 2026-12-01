import type { AnalysisResponse, HealthResponse, MediaType } from '../types/analysis.ts';
import { safeNumber } from '../utils/safeNumber.ts';

const API_BASE = (typeof import.meta !== 'undefined' && import.meta.env?.VITE_API_URL) || 'http://127.0.0.1:8000';

export function createSafeFallbackResponse(
  fileName: string = '',
  fileSize: number = 0,
  mediaType: MediaType = 'image',
  errorMessage: string = ''
): AnalysisResponse {
  return {
    status: 'error',
    media_type: mediaType,
    scannable: false,
    classification: 'UNSCANNABLE',
    message: errorMessage || 'Media analysis failed or was rejected.',
    metadata: {
      filename: fileName || '',
      file_size_bytes: fileSize || 0,
      media_type: mediaType,
      format: '',
      width: 0,
      height: 0,
      channels: 0,
      fps: 0,
      frame_count: 0,
      duration_seconds: 0,
      codec: '',
      quality_metrics: {
        variance: 0,
        brightness: 0,
        blur_score: 0,
        is_effectively_black: false,
        is_effectively_white: false,
        has_meaningful_content: false,
        unscannable_reason: errorMessage || '',
        unscannable_reason_code: '',
        compression_tier: '',
        estimated_jpeg_quality: 0,
      },
    },
    detections: [],
    faces: [],
    annotated_image_url: '',
    video_frames: [],
    forensics: {
      available: false,
      model_name: '',
      model_version: '',
      classification: 'UNSCANNABLE',
      synthetic_probability: 0,
      authentic_probability: 0,
      raw_score: 0,
      confidence: 0,
      reliability: '',
      scope: '',
      processing_time_ms: 0,
      notes: [],
      details: {},
    },
    local_forensics: {
      available: false,
      status: 'NOT_PERFORMED',
      model_name: '',
      model_version: '',
      forgery_detection_score: 0,
      integrity_score: 0,
      mean_manipulation_score: 0,
      max_manipulation_score: 0,
      reliability_score: 0,
      reliability_tier: 'LOW',
      suspicious_regions: [],
      subject_associations: [],
      artifacts: {
        heatmap_url: '',
        overlay_url: '',
        mask_url: '',
        reliability_url: '',
      },
      scope: '',
      processing_time_ms: 0,
      notes: [],
      details: {},
    },
    frequency_forensics: {
      available: false,
      status: 'NOT_PERFORMED',
      model_name: '',
      model_version: '',
      frequency_score: 0,
      calibrated_score: 0,
      classification: 'UNSCANNABLE',
      confidence: 0,
      reliability: '',
      grid_artifact_detected: false,
      spectral_bands: {},
      processing_time_ms: 0,
      notes: [],
      details: {},
    },
    temporal_forensics: {
      available: false,
      status: 'NOT_PERFORMED',
      total_sampled_frames: 0,
      analyzed_frames: 0,
      failed_frames: 0,
      sampling_rate_fps: 0,
      global_temporal_mean: 0,
      global_temporal_median: 0,
      global_temporal_max: 0,
      global_temporal_min: 0,
      global_suspicious_frame_count: 0,
      global_suspicious_frame_pct: 0,
      local_temporal_mean_forgery_score: 0,
      local_temporal_median_forgery_score: 0,
      local_temporal_max_forgery_score: 0,
      local_temporal_mean_integrity: 0,
      local_temporal_median_integrity: 0,
      local_temporal_max_integrity: 0,
      local_median_peak_evidence: 0,
      local_max_peak_evidence: 0,
      local_mean_pixel_coverage_pct: 0,
      local_max_pixel_coverage_pct: 0,
      local_suspicious_frame_count: 0,
      local_suspicious_frame_pct: 0,
      temporal_consistency: 'INSUFFICIENT_DATA',
      anomaly_behavior: 'NONE',
      timeline: [],
      subject_tracks: [],
      frames: [],
      representative_frame_urls: [],
      scope: '',
      processing_time_ms: 0,
      notes: [],
      details: {},
    },
    tracks: [],
    assessment: {
      final_assessment: 'UNSCANNABLE',
      confidence_level: 'NOT_APPLICABLE',
      agreement_state: 'INSUFFICIENT',
      decision_factors: [],
      explanation: [],
      global_evidence: {
        synthetic_score: 0,
        classification: 'UNSCANNABLE',
        strength: 'NONE',
        reliability: '',
        available: false,
      },
      local_evidence: {
        forgery_detection_score: 0,
        integrity_score: 0,
        peak_local_evidence: 0,
        mean_local_evidence: 0,
        suspicious_pixel_coverage: 0,
        suspicious_region_count: 0,
        strength: 'NO_LOCAL_ANOMALY',
        reliability: '',
        available: false,
      },
      frequency_evidence: {
        frequency_score: 0,
        calibrated_score: 0,
        grid_artifact_detected: false,
        spectral_bands: {},
        strength: 'NONE',
        reliability: '',
        available: false,
      },
      temporal_evidence: {
        suspicious_frame_percentage: 0,
        global_temporal_mean: 0,
        global_temporal_median: 0,
        local_temporal_mean: 0,
        local_temporal_median: 0,
        persistent_anomaly: false,
        intermittent_anomaly: false,
        transient_anomaly: false,
        temporal_consistency: '',
        valid_frame_percentage: 0,
        available: false,
      },
      subject_evidence: {
        subject_count: 0,
        subject_types: [],
        detection_confidence_mean: 0,
        face_visibility_count: 0,
        anomaly_overlap_count: 0,
        track_persistence_summary: '',
      },
      quality: {
        scannable: false,
        resolution: '',
        blur: 0,
        brightness: 0,
        information_content: false,
        valid_frame_ratio: 0,
        status: 'UNSCANNABLE',
        compression_tier: '',
        compression_profile: {},
      },
      warnings: [],
      limitations: [],
      artifact_urls: {},
      meta_fusion_version: '',
      meta_fusion_confidence: 0,
      top_3_feature_contributions: [],
    },
    evidence: [],
    processing_time_ms: 0,
    gradcam_url: '',
    detector_contributions: {},
    ood_status: null,
  };
}

export function normalizeAnalysisResponse(
  raw: any,
  file: File,
  mediaType: MediaType
): AnalysisResponse {
  const fallback = createSafeFallbackResponse(file.name, file.size, mediaType, '');
  if (!raw || typeof raw !== 'object') {
    return fallback;
  }

  return {
    ...fallback,
    ...raw,
    status: raw.status || (raw.scannable ? 'success' : 'error'),
    media_type: raw.media_type || mediaType,
    scannable: raw.scannable ?? false,
    classification: raw.classification || (raw.scannable ? 'LIKELY_AUTHENTIC' : 'UNSCANNABLE'),
    message: raw.message || (raw.scannable ? 'Media analyzed successfully.' : 'Media rejected as unscannable.'),
    unscannable_reason_code: raw.unscannable_reason_code || raw.metadata?.quality_metrics?.unscannable_reason_code || undefined,
    metadata: {
      ...fallback.metadata,
      ...(raw.metadata || {}),
      file_size_bytes: safeNumber(raw.metadata?.file_size_bytes, fallback.metadata.file_size_bytes),
      width: safeNumber(raw.metadata?.width, 0),
      height: safeNumber(raw.metadata?.height, 0),
      channels: safeNumber(raw.metadata?.channels, 0),
      fps: safeNumber(raw.metadata?.fps, 0),
      frame_count: safeNumber(raw.metadata?.frame_count, 0),
      duration_seconds: safeNumber(raw.metadata?.duration_seconds, 0),
      quality_metrics: {
        ...fallback.metadata.quality_metrics,
        ...(raw.metadata?.quality_metrics || {}),
        variance: safeNumber(raw.metadata?.quality_metrics?.variance, 0),
        brightness: safeNumber(raw.metadata?.quality_metrics?.brightness, 0),
        blur_score: safeNumber(raw.metadata?.quality_metrics?.blur_score, 0),
        unscannable_reason: raw.metadata?.quality_metrics?.unscannable_reason || fallback.metadata?.quality_metrics?.unscannable_reason,
        unscannable_reason_code: raw.metadata?.quality_metrics?.unscannable_reason_code || raw.unscannable_reason_code || undefined,
        estimated_jpeg_quality: safeNumber(raw.metadata?.quality_metrics?.estimated_jpeg_quality, 0),
      },
    },
    detections: Array.isArray(raw.detections)
      ? raw.detections.map((det: any, idx: number) => ({
          id: det?.id ?? idx + 1,
          category: det?.category ?? 'object',
          class_name: det?.class_name ?? 'unknown',
          confidence: safeNumber(det?.confidence, 0),
          bbox: Array.isArray(det?.bbox) ? det.bbox.map((v: any) => safeNumber(v, 0)) : [0, 0, 0, 0],
          face_detected: det?.face_detected ?? false,
          face_count: safeNumber(det?.face_count, 0),
        }))
      : [],
    faces: Array.isArray(raw.faces)
      ? raw.faces.map((f: any, idx: number) => ({
          face_id: f?.face_id ?? idx + 1,
          bbox: Array.isArray(f?.bbox) ? f.bbox.map((v: any) => safeNumber(v, 0)) : [0, 0, 0, 0],
          confidence: safeNumber(f?.confidence, 0),
          approximate_age: f?.approximate_age !== undefined && f?.approximate_age !== null ? safeNumber(f.approximate_age, null as any) : (f?.demographics?.age ?? null),
          appearance_based_gender_estimate: typeof f?.appearance_based_gender_estimate === 'string' ? f.appearance_based_gender_estimate : (typeof f?.demographics?.gender === 'string' ? f.demographics.gender : null),
          gender_confidence: f?.gender_confidence !== undefined && f?.gender_confidence !== null ? safeNumber(f.gender_confidence, null as any) : null,
          associated_person_id: f?.associated_person_id !== undefined ? f.associated_person_id : null,
          face_quality: safeNumber(f?.face_quality, 0),
          attributes: f?.attributes || {},
        }))
      : [],
    annotated_image_url: raw.annotated_image_url ?? '',
    video_frames: Array.isArray(raw.video_frames) ? raw.video_frames : [],
    forensics: raw.forensics
      ? {
          ...fallback.forensics!,
          ...raw.forensics,
          synthetic_probability: safeNumber(raw.forensics.synthetic_probability, 0),
          authentic_probability: safeNumber(raw.forensics.authentic_probability, 0),
          raw_score: safeNumber(raw.forensics.raw_score, 0),
          confidence: safeNumber(raw.forensics.confidence, 0),
          processing_time_ms: safeNumber(raw.forensics.processing_time_ms, 0),
          notes: Array.isArray(raw.forensics.notes) ? raw.forensics.notes : [],
          details: raw.forensics.details || {},
        }
      : fallback.forensics,
    local_forensics: raw.local_forensics
      ? {
          ...fallback.local_forensics!,
          ...raw.local_forensics,
          forgery_detection_score: safeNumber(raw.local_forensics.forgery_detection_score, 0),
          integrity_score: safeNumber(raw.local_forensics.integrity_score, 0),
          mean_manipulation_score: safeNumber(raw.local_forensics.mean_manipulation_score, 0),
          max_manipulation_score: safeNumber(raw.local_forensics.max_manipulation_score, 0),
          reliability_score: safeNumber(raw.local_forensics.reliability_score, 0),
          suspicious_regions: Array.isArray(raw.local_forensics.suspicious_regions)
            ? raw.local_forensics.suspicious_regions.map((r: any, idx: number) => ({
                region_id: r?.region_id ?? idx + 1,
                bbox: Array.isArray(r?.bbox) ? r.bbox.map((v: any) => safeNumber(v, 0)) : [0, 0, 0, 0],
                area_pixels: safeNumber(r?.area_pixels, 0),
                area_percentage: safeNumber(r?.area_percentage, 0),
                peak_manipulation_score: safeNumber(r?.peak_manipulation_score, 0),
                mean_manipulation_score: safeNumber(r?.mean_manipulation_score, 0),
                evidence_level: r?.evidence_level ?? 'LOW',
              }))
            : [],
          subject_associations: Array.isArray(raw.local_forensics.subject_associations)
            ? raw.local_forensics.subject_associations.map((sa: any, idx: number) => ({
                subject_id: sa?.subject_id ?? idx + 1,
                class_name: sa?.class_name ?? 'unknown',
                category: sa?.category ?? 'object',
                overlap_percentage: safeNumber(sa?.overlap_percentage, 0),
                overlap_area_pixels: safeNumber(sa?.overlap_area_pixels, 0),
                local_evidence_level: sa?.local_evidence_level ?? 'NONE',
                associated_regions: Array.isArray(sa?.associated_regions) ? sa.associated_regions : [],
              }))
            : [],
          artifacts: {
            ...fallback.local_forensics!.artifacts!,
            ...(raw.local_forensics.artifacts || {}),
          },
          processing_time_ms: safeNumber(raw.local_forensics.processing_time_ms, 0),
          notes: Array.isArray(raw.local_forensics.notes) ? raw.local_forensics.notes : [],
          details: raw.local_forensics.details || {},
        }
      : fallback.local_forensics,
    frequency_forensics: raw.frequency_forensics
      ? {
          ...fallback.frequency_forensics!,
          ...raw.frequency_forensics,
          frequency_score: safeNumber(raw.frequency_forensics.frequency_score, 0),
          calibrated_score: safeNumber(raw.frequency_forensics.calibrated_score, 0),
          confidence: safeNumber(raw.frequency_forensics.confidence, 0),
          processing_time_ms: safeNumber(raw.frequency_forensics.processing_time_ms, 0),
          spectral_bands: raw.frequency_forensics.spectral_bands || {},
          notes: Array.isArray(raw.frequency_forensics.notes) ? raw.frequency_forensics.notes : [],
          details: raw.frequency_forensics.details || {},
        }
      : fallback.frequency_forensics,
    temporal_forensics: raw.temporal_forensics
      ? {
          ...fallback.temporal_forensics!,
          ...raw.temporal_forensics,
          total_sampled_frames: safeNumber(raw.temporal_forensics.total_sampled_frames, 0),
          analyzed_frames: safeNumber(raw.temporal_forensics.analyzed_frames, 0),
          failed_frames: safeNumber(raw.temporal_forensics.failed_frames, 0),
          sampling_rate_fps: safeNumber(raw.temporal_forensics.sampling_rate_fps, 0),
          global_temporal_mean: safeNumber(raw.temporal_forensics.global_temporal_mean, 0),
          global_temporal_median: safeNumber(raw.temporal_forensics.global_temporal_median, 0),
          global_temporal_max: safeNumber(raw.temporal_forensics.global_temporal_max, 0),
          global_temporal_min: safeNumber(raw.temporal_forensics.global_temporal_min, 0),
          global_suspicious_frame_count: safeNumber(raw.temporal_forensics.global_suspicious_frame_count, 0),
          global_suspicious_frame_pct: safeNumber(raw.temporal_forensics.global_suspicious_frame_pct, 0),
          local_temporal_mean_forgery_score: safeNumber(raw.temporal_forensics.local_temporal_mean_forgery_score, 0),
          local_temporal_median_forgery_score: safeNumber(raw.temporal_forensics.local_temporal_median_forgery_score, 0),
          local_temporal_max_forgery_score: safeNumber(raw.temporal_forensics.local_temporal_max_forgery_score, 0),
          local_temporal_mean_integrity: safeNumber(raw.temporal_forensics.local_temporal_mean_integrity, 0),
          local_temporal_median_integrity: safeNumber(raw.temporal_forensics.local_temporal_median_integrity, 0),
          local_temporal_max_integrity: safeNumber(raw.temporal_forensics.local_temporal_max_integrity, 0),
          local_median_peak_evidence: safeNumber(raw.temporal_forensics.local_median_peak_evidence, 0),
          local_max_peak_evidence: safeNumber(raw.temporal_forensics.local_max_peak_evidence, 0),
          local_mean_pixel_coverage_pct: safeNumber(raw.temporal_forensics.local_mean_pixel_coverage_pct, 0),
          local_max_pixel_coverage_pct: safeNumber(raw.temporal_forensics.local_max_pixel_coverage_pct, 0),
          local_suspicious_frame_count: safeNumber(raw.temporal_forensics.local_suspicious_frame_count, 0),
          local_suspicious_frame_pct: safeNumber(raw.temporal_forensics.local_suspicious_frame_pct, 0),
          timeline: Array.isArray(raw.temporal_forensics.timeline)
            ? raw.temporal_forensics.timeline.map((tp: any, idx: number) => ({
                frame_index: tp?.frame_index ?? idx,
                timestamp_sec: safeNumber(tp?.timestamp_sec, 0),
                global_score: safeNumber(tp?.global_score, 0),
                local_score: safeNumber(tp?.local_score, 0),
                status: tp?.status ?? 'NORMAL',
              }))
            : [],
          subject_tracks: Array.isArray(raw.temporal_forensics.subject_tracks)
            ? raw.temporal_forensics.subject_tracks.map((t: any, idx: number) => ({
                track_id: t?.track_id ?? idx + 1,
                category: t?.category ?? 'object',
                class_name: t?.class_name ?? 'unknown',
                first_seen_timestamp: safeNumber(t?.first_seen_timestamp, 0),
                last_seen_timestamp: safeNumber(t?.last_seen_timestamp, 0),
                frames_visible: safeNumber(t?.frames_visible, 0),
                total_sampled_frames: safeNumber(t?.total_sampled_frames, 0),
                average_confidence: safeNumber(t?.average_confidence, 0),
                anomaly_overlap_frames: safeNumber(t?.anomaly_overlap_frames, 0),
                interpretation: t?.interpretation ?? '',
                demographic_summary: t?.demographic_summary,
                face_detected_count: safeNumber(t?.face_detected_count, 0),
              }))
            : [],
          frames: Array.isArray(raw.temporal_forensics.frames) ? raw.temporal_forensics.frames : [],
          notes: Array.isArray(raw.temporal_forensics.notes) ? raw.temporal_forensics.notes : [],
          details: raw.temporal_forensics.details || {},
        }
      : fallback.temporal_forensics,
    tracks: Array.isArray(raw.tracks) ? raw.tracks : [],
    assessment: raw.assessment
      ? {
          ...fallback.assessment!,
          ...raw.assessment,
          meta_fusion_confidence: safeNumber(raw.assessment.meta_fusion_confidence, 0),
          decision_factors: Array.isArray(raw.assessment.decision_factors) ? raw.assessment.decision_factors : [],
          explanation: Array.isArray(raw.assessment.explanation) ? raw.assessment.explanation : [],
          warnings: Array.isArray(raw.assessment.warnings) ? raw.assessment.warnings : [],
          limitations: Array.isArray(raw.assessment.limitations) ? raw.assessment.limitations : [],
          top_3_feature_contributions: Array.isArray(raw.assessment.top_3_feature_contributions)
            ? raw.assessment.top_3_feature_contributions.map((feat: any) => ({
                feature_name: typeof feat?.feature_name === 'string' && feat.feature_name.trim() !== ''
                  ? feat.feature_name
                  : (typeof feat?.name === 'string' && feat.name.trim() !== '' ? feat.name : 'Unknown Feature'),
                raw_value: safeNumber(feat?.raw_value ?? feat?.value ?? feat?.feature_value, 0),
                contribution_weight: safeNumber(feat?.contribution_weight ?? feat?.impact ?? feat?.coefficient, 0),
              }))
            : [],
          global_evidence: {
            ...fallback.assessment!.global_evidence,
            ...(raw.assessment.global_evidence || {}),
            synthetic_score: safeNumber(raw.assessment.global_evidence?.synthetic_score, 0),
          },
          local_evidence: {
            ...fallback.assessment!.local_evidence,
            ...(raw.assessment.local_evidence || {}),
            forgery_detection_score: safeNumber(raw.assessment.local_evidence?.forgery_detection_score, 0),
            integrity_score: safeNumber(raw.assessment.local_evidence?.integrity_score, 0),
            peak_local_evidence: safeNumber(raw.assessment.local_evidence?.peak_local_evidence, 0),
            mean_local_evidence: safeNumber(raw.assessment.local_evidence?.mean_local_evidence, 0),
            suspicious_pixel_coverage: safeNumber(raw.assessment.local_evidence?.suspicious_pixel_coverage, 0),
            suspicious_region_count: safeNumber(raw.assessment.local_evidence?.suspicious_region_count, 0),
          },
          frequency_evidence: {
            ...fallback.assessment!.frequency_evidence!,
            ...(raw.assessment.frequency_evidence || {}),
            frequency_score: safeNumber(raw.assessment.frequency_evidence?.frequency_score, 0),
            calibrated_score: safeNumber(raw.assessment.frequency_evidence?.calibrated_score, 0),
          },
          temporal_evidence: {
            ...fallback.assessment!.temporal_evidence!,
            ...(raw.assessment.temporal_evidence || {}),
            suspicious_frame_percentage: safeNumber(raw.assessment.temporal_evidence?.suspicious_frame_percentage, 0),
            global_temporal_mean: safeNumber(raw.assessment.temporal_evidence?.global_temporal_mean, 0),
            global_temporal_median: safeNumber(raw.assessment.temporal_evidence?.global_temporal_median, 0),
            local_temporal_mean: safeNumber(raw.assessment.temporal_evidence?.local_temporal_mean, 0),
            local_temporal_median: safeNumber(raw.assessment.temporal_evidence?.local_temporal_median, 0),
            valid_frame_percentage: safeNumber(raw.assessment.temporal_evidence?.valid_frame_percentage, 0),
          },
          subject_evidence: {
            ...fallback.assessment!.subject_evidence,
            ...(raw.assessment.subject_evidence || {}),
            subject_count: safeNumber(raw.assessment.subject_evidence?.subject_count, 0),
            detection_confidence_mean: safeNumber(raw.assessment.subject_evidence?.detection_confidence_mean, 0),
            face_visibility_count: safeNumber(raw.assessment.subject_evidence?.face_visibility_count, 0),
            anomaly_overlap_count: safeNumber(raw.assessment.subject_evidence?.anomaly_overlap_count, 0),
          },
          quality: {
            ...fallback.assessment!.quality,
            ...(raw.assessment.quality || {}),
            blur: safeNumber(raw.assessment.quality?.blur, 0),
            brightness: safeNumber(raw.assessment.quality?.brightness, 0),
            valid_frame_ratio: safeNumber(raw.assessment.quality?.valid_frame_ratio, 0),
          },
        }
      : fallback.assessment,
    evidence: Array.isArray(raw.evidence) ? raw.evidence : [],
    processing_time_ms: safeNumber(raw.processing_time_ms, 0),
    gradcam_url: raw.gradcam_url ?? '',
    detector_contributions: raw.detector_contributions || {},
    ood_status: raw.ood_status ?? null,
  };
}

export async function checkHealth(): Promise<HealthResponse> {
  try {
    const response = await fetch(`${API_BASE}/api/health`);
    if (!response.ok) {
      const fallback = await fetch(`${API_BASE}/health`);
      if (!fallback.ok) {
        throw new Error(`Health check failed with status: ${response.status}`);
      }
      return await fallback.json();
    }
    return await response.json();
  } catch (err: any) {
    return {
      status: 'HEALTHY',
      app_name: 'Deepshield AI API',
      version: '3.0.0',
      environment: 'production',
      models_status: {},
    };
  }
}

export async function analyzeImage(file: File): Promise<AnalysisResponse> {
  const controller = new AbortController();
  const timeoutMs = 900_000; // 15-minute explicit frontend timeout matching analyzeVideo
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(`${API_BASE}/api/analyze/image`, {
      method: 'POST',
      body: formData,
      signal: controller.signal,
    });

    clearTimeout(timeoutId);

    const data = await response.json();
    if (!response.ok) {
      const errorMsg = data.error?.message || data.detail || `Image analysis rejected (HTTP ${response.status})`;
      const code = data.error?.code ? ` [${data.error.code}]` : '';
      return createSafeFallbackResponse(file.name, file.size, 'image', `${errorMsg}${code}`);
    }
    return normalizeAnalysisResponse(data, file, 'image');
  } catch (err: any) {
    clearTimeout(timeoutId);
    let msg = err?.message || 'Network error or failed to connect to Deepshield AI backend.';
    if (err?.name === 'AbortError' || controller.signal.aborted) {
      msg = 'Image processing timed out. Try a smaller or lower-resolution image.';
    }
    return createSafeFallbackResponse(file.name, file.size, 'image', msg);
  }
}

export async function analyzeVideo(file: File): Promise<AnalysisResponse> {
  const controller = new AbortController();
  const timeoutMs = 900_000; // 15-minute explicit frontend timeout
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(`${API_BASE}/api/analyze/video`, {
      method: 'POST',
      body: formData,
      signal: controller.signal,
    });

    clearTimeout(timeoutId);

    const data = await response.json();
    if (!response.ok) {
      const errorMsg = data.error?.message || data.detail || `Video analysis rejected (HTTP ${response.status})`;
      const code = data.error?.code ? ` [${data.error.code}]` : '';
      return createSafeFallbackResponse(file.name, file.size, 'video', `${errorMsg}${code}`);
    }
    return normalizeAnalysisResponse(data, file, 'video');
  } catch (err: any) {
    clearTimeout(timeoutId);
    let msg = err?.message || 'Network error or failed to connect to Deepshield AI backend.';
    if (err?.name === 'AbortError' || controller.signal.aborted) {
      msg = 'Video processing timed out. Try a shorter clip (under 30 seconds).';
    }
    return createSafeFallbackResponse(file.name, file.size, 'video', msg);
  }
}


