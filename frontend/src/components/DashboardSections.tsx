import React from 'react';
import {
  Users,
  Globe,
  Grid,
  Film,
  FileSearch,
  Scale,
  Clock,
  CheckCircle2,
  XCircle,
  HelpCircle,
  AlertCircle,
  Car,
  Dog,
  Box,
  UserCheck,
  UserX,
  Smile,
  ShieldCheck,
  ShieldAlert,
  AlertTriangle,
  Info,
  Cpu,
  BarChart3,
  Crosshair
} from 'lucide-react';

import { AnalysisResponse, FaceItem } from '../types/analysis';
import { safeReplace } from '../utils/safeString';
import { safeNumber, safeToFixed } from '../utils/safeNumber';
import { mapVerdict } from '../utils/verdictMapper';
import { ConfidenceMeter } from './ConfidenceMeter';
import { CollapsibleSection } from './CollapsibleSection';

interface DashboardSectionsProps {
  analysis: AnalysisResponse | null;
}

const API_BASE = (typeof import.meta !== 'undefined' && import.meta.env?.VITE_API_URL) || 'http://127.0.0.1:8000';

const resolveArtifactUrl = (url?: string | null): string => {
  if (!url) return '';
  if (url.startsWith('http://') || url.startsWith('https://')) return url;
  return `${API_BASE}${url.startsWith('/') ? '' : '/'}${url}`;
};

interface FaceDemographicsProps {
  face: FaceItem;
  isSuppressed: boolean;
  faceKey: string;
}

const FaceDemographics: React.FC<FaceDemographicsProps> = ({ face, isSuppressed }) => {
  const [showUnreliable, setShowUnreliable] = React.useState(false);
  const [showWhy, setShowWhy] = React.useState(false);

  if (isSuppressed && !showUnreliable) {
    return (
      <div
        style={{
          background: 'rgba(168, 85, 247, 0.1)',
          border: '1px solid rgba(168, 85, 247, 0.3)',
          padding: '10px 12px',
          borderRadius: '8px',
          fontSize: '0.78rem',
          color: '#d8b4fe',
          display: 'flex',
          flexDirection: 'column',
          gap: '8px'
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '6px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <ShieldAlert size={14} style={{ color: '#c084fc', flexShrink: 0 }} />
            <span style={{ fontWeight: 600 }}>Demographics suppressed for synthetic media.</span>
          </div>
          <button
            type="button"
            onClick={() => setShowWhy(!showWhy)}
            style={{
              background: 'transparent',
              border: 'none',
              color: '#38bdf8',
              fontSize: '0.72rem',
              cursor: 'pointer',
              textDecoration: 'underline',
              padding: 0
            }}
          >
            {showWhy ? 'Hide info' : 'Why is this suppressed?'}
          </button>
        </div>

        {showWhy && (
          <div
            style={{
              background: 'var(--purple-bg, #f3e8ff)',
              border: '1px solid var(--purple-border, #d8b4fe)',
              padding: '8px 10px',
              borderRadius: '6px',
              fontSize: '0.74rem',
              color: 'var(--purple-text, #581c87)',
              lineHeight: 1.45
            }}
          >
            Demographic estimates (age/gender) are unreliable on AI-generated faces because the underlying models were trained on real human faces. To avoid misleading results, they are suppressed when synthetic manipulation is detected.
          </div>
        )}

        <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '2px' }}>
          <button
            type="button"
            onClick={() => setShowUnreliable(true)}
            className="chip"
            style={{
              background: 'var(--bg-tertiary, #f1f5f9)',
              border: '1px solid var(--border-color, #e2e8f0)',
              color: 'var(--text-dim, #64748b)',
              fontSize: '0.7rem',
              padding: '3px 8px',
              borderRadius: '4px',
              cursor: 'pointer'
            }}
          >
            Show unreliable estimate (advanced)
          </button>
        </div>
      </div>
    );
  }

  return (
    <div style={{ background: isSuppressed ? 'var(--warning-bg, #fef3c7)' : 'rgba(8, 145, 178, 0.05)', border: isSuppressed ? '1px solid var(--warning-border, #fcd34d)' : 'none', padding: '8px 10px', borderRadius: '8px', fontSize: '0.78rem', display: 'flex', flexDirection: 'column', gap: '4px' }}>
      {isSuppressed && (
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px', paddingBottom: '4px', borderBottom: '1px solid var(--warning-border, #fcd34d)' }}>
          <span className="chip" style={{ background: 'var(--warning-bg, #fef3c7)', color: 'var(--warning-text, #78350f)', border: '1px solid var(--warning-border, #fcd34d)', fontSize: '0.65rem', padding: '1px 5px', fontWeight: 700 }}>
            UNRELIABLE / EXPERIMENTAL
          </span>
          <button
            type="button"
            onClick={() => setShowUnreliable(false)}
            style={{
              background: 'transparent',
              border: 'none',
              color: 'var(--text-dim, #64748b)',
              fontSize: '0.7rem',
              cursor: 'pointer',
              textDecoration: 'underline',
              padding: 0
            }}
          >
            Hide estimate
          </button>
        </div>
      )}

      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span style={{ color: '#64748b' }}>Approximate Age:</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span className="mono" style={{ color: '#0f172a', fontWeight: 600 }}>
            {face.approximate_age ? `~${face.approximate_age} yrs` : 'N/A'}
          </span>
          {face.approximate_age && face.age_confidence !== undefined && face.age_confidence !== null && face.age_confidence < 0.7 && (
            <span
              className="chip"
              title="Gender and age estimation are unreliable on low-resolution or ambiguous faces."
              style={{ background: 'var(--warning-bg, #fef3c7)', color: 'var(--warning-text, #78350f)', border: '1px solid var(--warning-border, #fcd34d)', fontSize: '0.65rem', padding: '1px 5px', fontWeight: 700 }}
            >
              LOW CONFIDENCE
            </span>
          )}
        </div>
      </div>

      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span style={{ color: '#64748b' }}>Appearance-based Gender:</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          {face.gender_abstention || (face.gender_confidence !== undefined && face.gender_confidence !== null && face.gender_confidence < 0.7) ? (
            <span
              style={{
                fontStyle: 'italic',
                color: 'var(--text-dim, #64748b)',
                borderBottom: '1px dashed #94a3b8',
                paddingBottom: '1px'
              }}
              title="Demographics suppressed (low confidence or ensemble disagreement)"
            >
              Gender: Insufficient confidence
            </span>
          ) : (
            <span style={{ color: '#0f172a', fontWeight: 600 }}>
              {face.appearance_based_gender_estimate || 'N/A'}
            </span>
          )}
          {((face.gender_confidence !== undefined && face.gender_confidence !== null && face.gender_confidence < 0.7) || face.gender_abstention) && (
            <span
              className="chip"
              title="Confidence below 70% or classifier disagreement. Gender estimate suppressed."
              style={{ background: 'var(--warning-bg, #fef3c7)', color: 'var(--warning-text, #78350f)', border: '1px solid var(--warning-border, #fcd34d)', fontSize: '0.65rem', padding: '1px 5px', fontWeight: 700 }}
            >
              LOW CONFIDENCE
            </span>
          )}
        </div>
      </div>

      {face.attributes?.landmark_count !== undefined && (
        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
          <span style={{ color: '#64748b' }}>Landmarks:</span>
          <span className="mono" style={{ color: '#0f172a', fontWeight: 600 }}>
            {face.attributes.landmark_count > 0 ? `${face.attributes.landmark_count} pts` : 'Detected'}
          </span>
        </div>
      )}
    </div>
  );
};

export const DashboardSections: React.FC<DashboardSectionsProps> = ({ analysis }) => {
  const [forensicView, setForensicView] = React.useState<'overlay' | 'heatmap' | 'mask' | 'reliability'>('overlay');
  const isAnalyzed = !!analysis;
  const isScannable = analysis?.scannable ?? false;
  const isOODGated = analysis?.ood_status === 'unknown_synthesis' || analysis?.classification === 'UNKNOWN_SYNTHESIS';
  const isGlobalAuthenticVeto = Boolean(
    analysis?.global_authentic_veto_applied ||
    analysis?.assessment?.global_authentic_veto_applied ||
    (analysis as any)?.assessment_report?.global_authentic_veto_applied
  );

  const systemVerdict = mapVerdict(analysis);
  const isOverallLikelyManipulated =
    !isGlobalAuthenticVeto && (
      systemVerdict.tier === 'LIKELY MANIPULATED' ||
      systemVerdict.tier === 'STRONGLY MANIPULATED' ||
      (systemVerdict.headline || '').toUpperCase().includes('MANIPULATED') ||
      (analysis?.classification || '').toUpperCase().includes('MANIPULATED') ||
      (analysis?.assessment?.final_assessment || '').toUpperCase().includes('MANIPULATED')
    );

  const isSyntheticOrManipulated =
    !isGlobalAuthenticVeto && (
      isOODGated ||
      (analysis?.localization_override_applied ?? analysis?.assessment?.localization_override_applied ?? false) ||
      analysis?.classification === 'LIKELY_MANIPULATED' ||
      analysis?.classification === 'LIKELY_AI_GENERATED' ||
      analysis?.classification === 'UNKNOWN_SYNTHESIS' ||
      analysis?.assessment?.final_assessment === 'LIKELY_MANIPULATED' ||
      analysis?.assessment?.final_assessment === 'LIKELY_AI_GENERATED' ||
      analysis?.assessment?.final_assessment === 'UNKNOWN_SYNTHESIS'
    );

  const isTruForSafetyOverride =
    !isGlobalAuthenticVeto && (
      Boolean(analysis?.trufor_safety_override_applied ?? analysis?.assessment?.trufor_safety_override_applied) ||
      Boolean(analysis?.assessment?.warnings?.some(w => w.includes('Strong local forensic anomalies detected') || w.includes('TruFor Safety Override') || w.includes('TruFor peak') || w.includes('Forensic Override') || w.includes('TruFor Forensic Override'))) ||
      Boolean(analysis?.assessment?.decision_factors?.some(df => df.source === 'TruFor Safety Override' || df.source === 'TruFor Forensic Override' || df.source === 'Forensic Conflict Resolution'))
    );

  const detections = analysis?.detections || [];
  const faces = analysis?.faces || [];
  const manipulatedObjects = analysis?.manipulated_objects || [];
  const forensics = analysis?.forensics;
  const localForensics = analysis?.local_forensics;
  const frequencyForensics = analysis?.frequency_forensics;

  const getCategoryIcon = (category: string) => {
    switch (category) {
      case 'person':
        return <Users size={16} style={{ color: 'var(--cyan-primary)' }} />;
      case 'animal':
        return <Dog size={16} style={{ color: 'var(--emerald)' }} />;
      case 'vehicle':
        return <Car size={16} style={{ color: 'var(--amber)' }} />;
      default:
        return <Box size={16} style={{ color: 'var(--indigo)' }} />;
    }
  };

  const qm = analysis?.metadata?.quality_metrics;
  const isHeavyCompression =
    qm?.compression_tier === 'HEAVY' ||
    analysis?.assessment?.quality?.compression_tier === 'HEAVY' ||
    (qm?.estimated_jpeg_quality !== undefined && qm?.estimated_jpeg_quality !== null && qm?.estimated_jpeg_quality < 80) ||
    (analysis?.assessment?.quality?.estimated_jpeg_quality !== undefined && analysis?.assessment?.quality?.estimated_jpeg_quality !== null && analysis?.assessment?.quality?.estimated_jpeg_quality < 80);
  const estimatedQ = qm?.estimated_jpeg_quality ?? analysis?.assessment?.quality?.estimated_jpeg_quality;

  return (

    <>
      {/* SECTION 3 WARNING BANNER: HEAVY COMPRESSION (Phase 57 Priority 2.1) */}
      {isHeavyCompression && (
        <div className="col-12" style={{ marginBottom: '14px' }}>
          <div
            style={{
              background: 'var(--amber-bg, rgba(245, 158, 11, 0.12))',
              border: '1.5px solid var(--amber-border, rgba(245, 158, 11, 0.55))',
              borderRadius: '10px',
              padding: '12px 16px',
              display: 'flex',
              alignItems: 'flex-start',
              gap: '12px',
              color: 'var(--amber-text, #b45309)'
            }}
          >
            <ShieldAlert size={22} style={{ flexShrink: 0, marginTop: '2px', color: '#d97706' }} />
            <div>
              <div style={{ fontWeight: 800, fontSize: '0.88rem', marginBottom: '3px' }}>
                Heavy Compression Warning (Section 3 Quality Inspection)
              </div>
              <div style={{ fontSize: '0.84rem', lineHeight: 1.45 }}>
                This image has been heavily compressed. Detection accuracy is reduced. For accurate analysis, upload the original file.
              </div>
              <div style={{ fontSize: '0.78rem', marginTop: '4px', fontWeight: 700 }}>
                {estimatedQ !== undefined && estimatedQ !== null ? `Estimated quality: Q${estimatedQ}` : 'Estimated quality: Q < 80'}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* SECTION 4: DETECTED SUBJECTS & PERSON ANALYSIS */}
      <div className="col-12">
        <div className="glass-card">
          <div className="card-title" style={{ justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <Users className="card-title-icon" size={20} />
              <span>4. Detected Subjects & Person Analysis (YOLO26m & InsightFace)</span>
            </div>
            {isAnalyzed && isScannable && (
              <span className="chip" style={{ background: 'var(--info-bg, #e0f2fe)', color: 'var(--info-text, #075985)', border: '1px solid var(--info-border, #7dd3fc)', fontSize: '0.75rem', fontWeight: 700 }}>
                {detections.length} SUBJECTS DETECTED | {faces.length} FACES ANALYZED
              </span>
            )}
          </div>

          {isAnalyzed && isScannable ? (
            detections.length > 0 || faces.length > 0 ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                {detections.length === 0 && faces.length > 0 && (
                  <div style={{
                    background: 'var(--info-bg, #e0f2fe)',
                    border: '1px solid var(--info-border, #7dd3fc)',
                    borderRadius: '8px',
                    padding: '10px 14px',
                    fontSize: '0.85rem',
                    color: 'var(--info-text, #075985)',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '8px'
                  }}>
                    <UserCheck size={16} />
                    <span>No full-body subjects detected. Analyzed {faces.length} standalone face(s).</span>
                  </div>
                )}

                {/* Subject Cards Grid */}
                {detections.length > 0 && (
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))', gap: '12px' }}>
                    {detections.map((det) => {
                      const matchedFace = faces.find((f) => f.associated_person_id === det.id || f.face_id === det.associated_face_id);
                      const confColor = det.confidence >= 0.70 ? '#0891b2' : (det.confidence >= 0.40 ? '#d97706' : '#94a3b8');
                      return (
                        <div
                          key={`det-${det.id}`}
                          style={{
                            background: 'var(--bg-card, #ffffff)',
                            border: '1px solid var(--border-color, #e2e8f0)',
                            borderRadius: '12px',
                            padding: '14px 16px',
                            display: 'flex',
                            flexDirection: 'column',
                            gap: '8px',
                            boxShadow: 'var(--shadow-sm)'
                          }}
                        >
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 700 }}>
                              {getCategoryIcon(det.category)}
                              <span style={{ textTransform: 'capitalize', color: '#0f172a' }}>
                                {det.class_name} #{det.id}
                              </span>
                            </div>
                            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                              {(det.confidence < 0.25 || det.is_weak_detection) && (
                                <span
                                  className="chip"
                                  title="Confidence between 10% and 25%. Low-confidence detection."
                                  style={{
                                    background: 'var(--warning-bg, #fef3c7)',
                                    color: 'var(--warning-text, #78350f)',
                                    border: '1px solid var(--warning-border, #fcd34d)',
                                    fontSize: '0.65rem',
                                    padding: '1px 5px',
                                    fontWeight: 700
                                  }}
                                >
                                  LOW CONFIDENCE
                                </span>
                              )}
                              <span className="mono" style={{ fontSize: '0.8rem', color: confColor, fontWeight: 700 }}>
                                {safeToFixed(det.confidence * 100, 0)}% conf
                              </span>
                            </div>
                          </div>

                          <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
                            BBox: [{det.bbox.map((v) => Math.round(v)).join(', ')}]
                          </div>

                          {det.category === 'person' && (
                            <div style={{ marginTop: '4px', paddingTop: '8px', borderTop: '1px solid var(--border-color, #e2e8f0)' }}>
                              <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '0.8rem', marginBottom: '4px' }}>
                                {det.face_detected ? (
                                  <>
                                    <UserCheck size={14} style={{ color: 'var(--emerald)' }} />
                                    <span style={{ color: '#16a34a', fontWeight: 600 }}>Face Detected: YES</span>
                                  </>
                                ) : (
                                  <>
                                    <UserX size={14} style={{ color: 'var(--text-dim)' }} />
                                    <span style={{ color: 'var(--text-muted)' }}>Face Detected: NO</span>
                                  </>
                                )}
                              </div>

                              {matchedFace && (
                                <FaceDemographics
                                  face={matchedFace}
                                  isSuppressed={isSyntheticOrManipulated}
                                  faceKey={`det-face-${det.id}-${matchedFace.face_id}`}
                                />
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}

                {/* Standalone Faces Grid */}
                {(() => {
                  const standaloneFaces = faces.filter(
                    (f) => !detections.some((d) => d.associated_face_id === f.face_id || f.associated_person_id === d.id)
                  );
                  if (standaloneFaces.length === 0) return null;
                  return (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                      {detections.length > 0 && (
                        <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', fontWeight: 600 }}>
                          Standalone / Unassociated Face Analysis ({standaloneFaces.length}):
                        </div>
                      )}
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))', gap: '12px' }}>
                        {standaloneFaces.map((face) => {
                          const conf = safeNumber(face.confidence);
                          const confColor = conf >= 0.70 ? '#0891b2' : (conf >= 0.40 ? '#d97706' : '#94a3b8');
                          return (
                            <div
                              key={`standalone-face-${face.face_id}`}
                              style={{
                                background: 'var(--bg-card, #ffffff)',
                                border: '1px solid var(--border-color, #e2e8f0)',
                                borderRadius: '12px',
                                padding: '14px 16px',
                                display: 'flex',
                                flexDirection: 'column',
                                gap: '8px',
                                boxShadow: 'var(--shadow-sm)'
                              }}
                            >
                              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 700 }}>
                                  <UserCheck size={16} style={{ color: 'var(--emerald)' }} />
                                  <span style={{ color: '#0f172a' }}>Face #{face.face_id}</span>
                                  <span className="chip" style={{ fontSize: '0.7rem', padding: '2px 6px', background: 'var(--info-bg, #e0f2fe)', color: 'var(--info-text, #075985)', border: '1px solid var(--info-border, #7dd3fc)' }}>
                                    Standalone Face
                                  </span>
                                </div>
                                <span className="mono" style={{ fontSize: '0.8rem', color: confColor, fontWeight: 700 }}>
                                  {safeToFixed(conf * 100, 0)}% conf
                                </span>
                              </div>

                              <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
                                BBox: [{face.bbox ? face.bbox.map((v) => Math.round(v)).join(', ') : 'N/A'}]
                              </div>

                              <div style={{ marginTop: '4px', paddingTop: '8px', borderTop: '1px solid var(--border-color, #e2e8f0)' }}>
                                <FaceDemographics
                                  face={face}
                                  isSuppressed={isSyntheticOrManipulated}
                                  faceKey={`standalone-face-${face.face_id}`}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  );
                })()}

                {/* Secondary Low-Confidence Fallback Detections */}
                {(() => {
                  const weakDets = (analysis?.weak_detections || []).filter(
                    (w) => !detections.some((d) => d.id === w.id || (Math.abs(d.bbox[0] - w.bbox[0]) < 5 && Math.abs(d.bbox[1] - w.bbox[1]) < 5))
                  );
                  if (weakDets.length === 0) return null;
                  return (
                    <div style={{ marginTop: '12px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '0.8rem', color: 'var(--text-muted)', fontWeight: 600 }}>
                        <span>Secondary Fallback Detections (10% - 25% confidence, {weakDets.length}):</span>
                        <span className="chip" style={{ background: '#fef3c7', color: '#78350f', border: '1px solid #fcd34d', fontSize: '0.65rem' }}>
                          EXCLUDED FROM MANIPULATION COVERAGE
                        </span>
                      </div>
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(240px, 1fr))', gap: '10px' }}>
                        {weakDets.map((wDet) => (
                          <div
                            key={`weak-det-${wDet.id}`}
                            style={{
                              background: '#f8fafc',
                              border: '1px dashed #cbd5e1',
                              borderRadius: '8px',
                              padding: '10px 12px',
                              display: 'flex',
                              flexDirection: 'column',
                              gap: '6px'
                            }}
                          >
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                              <span style={{ fontWeight: 600, textTransform: 'capitalize', color: '#475569', fontSize: '0.85rem' }}>
                                {wDet.class_name} #{wDet.id}
                              </span>
                              <span className="chip" style={{ background: '#fef3c7', color: '#78350f', border: '1px solid #fcd34d', fontSize: '0.65rem', fontWeight: 700 }}>
                                LOW CONFIDENCE ({safeToFixed(wDet.confidence * 100, 0)}%)
                              </span>
                            </div>
                            <div className="mono" style={{ fontSize: '0.7rem', color: '#94a3b8' }}>
                              BBox: [{wDet.bbox.map((v) => Math.round(v)).join(', ')}]
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  );
                })()}
              </div>
            ) : (
              <div className="standby-card">
                <Smile className="standby-icon" />
                <div className="standby-text">No objects detected by YOLO26m. Try a different image.</div>
              </div>
            )
          ) : isAnalyzed && !isScannable ? (
            <div className="standby-card" style={{ borderColor: 'var(--amber, #f59e0b)' }}>
              <AlertTriangle className="standby-icon" style={{ color: 'var(--amber, #f59e0b)' }} />
              <div className="standby-text" style={{ color: 'var(--amber-text, #92400e)' }}>Media was rejected before object detection.</div>
            </div>
          ) : (
            <div className="standby-card">
              <Users className="standby-icon" />
              <div className="standby-text">Upload media and execute analysis to detect subjects and faces.</div>
            </div>
          )}
        </div>
      </div>

      {/* SECTION 4.5: OBJECT-LEVEL MANIPULATION FINDINGS */}
      <div className="col-12" id="object-manipulation-findings-section">
        <div className="glass-card">
          <div className="card-title" style={{ justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <Crosshair className="card-title-icon" size={20} />
              <span>4.5. Object-Level Manipulation Findings (Dense Localization & Object Mask Overlap)</span>
            </div>
            {isAnalyzed && isScannable && (
              <span className="chip" style={{ background: 'rgba(168, 85, 247, 0.15)', color: '#c084fc', fontSize: '0.75rem', fontWeight: 700 }}>
                {manipulatedObjects.length} OBJECTS EVALUATED
              </span>
            )}
          </div>

          {isAnalyzed && isScannable ? (
            manipulatedObjects.length > 0 ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                  Pixel-level manipulation probability maps generated by dense localization models are spatially intersected with detected object bounding boxes to compute manipulation coverage.
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(300px, 1fr))', gap: '14px' }}>
                  {manipulatedObjects.map((obj, idx) => {
                    const coverage = safeNumber(obj.manipulation_coverage) > 1
                      ? safeNumber(obj.manipulation_coverage) / 100
                      : safeNumber(obj.manipulation_coverage);

                    const isLikelyManipulatedStatus = (obj.status || '').toUpperCase().includes('LIKELY') && (obj.status || '').toUpperCase().includes('MANIPULATED');
                    const isOverrideTrigger = !isGlobalAuthenticVeto && coverage > 0.70;
                    const isVetoedObject = isGlobalAuthenticVeto && (obj.status === 'LIKELY MANIPULATED' || isLikelyManipulatedStatus || coverage > 0.70);

                    const truforPeak = Math.max(
                      safeNumber((obj as any)?.attributes?.peak_anomaly),
                      safeNumber((obj as any)?.attributes?.trufor_peak),
                      safeNumber(localForensics?.max_manipulation_score),
                      safeNumber(analysis?.assessment?.local_evidence?.peak_local_evidence),
                      safeNumber((analysis?.assessment?.local_evidence as any)?.max_manipulation_score),
                      0
                    );
                    const isFace = (obj.label || '').toLowerCase().includes('face');
                    const isLowCoverage = coverage <= 0.70;
                    const hasHighTruforPeakOnFace = !isVetoedObject && isFace && isLowCoverage && truforPeak > 0.80;

                    let displayStatus = obj.status;
                    let isLikely = !isVetoedObject && (obj.status === 'LIKELY MANIPULATED' || isLikelyManipulatedStatus || isOverrideTrigger);
                    let isPossibly = !isVetoedObject && obj.status === 'POSSIBLY MANIPULATED';

                    if (isOverallLikelyManipulated && !isVetoedObject && !hasHighTruforPeakOnFace) {
                      if (coverage > 0.35) {
                        displayStatus = 'LIKELY MANIPULATED';
                        isLikely = true;
                        isPossibly = false;
                      } else if (coverage >= 0.10 && coverage <= 0.35) {
                        displayStatus = 'POSSIBLY MANIPULATED';
                        isLikely = false;
                        isPossibly = true;
                      }
                    }

                    const statusColor = isVetoedObject
                      ? 'var(--success-text, #15803d)'
                      : hasHighTruforPeakOnFace
                      ? 'var(--warning-text, #92400e)'
                      : isLikely
                      ? 'var(--danger-text, #991b1b)'
                      : isPossibly
                      ? 'var(--warning-text, #92400e)'
                      : 'var(--success-text, #15803d)';

                    const statusFillColor = isVetoedObject
                      ? 'var(--emerald, #16a34a)'
                      : hasHighTruforPeakOnFace
                      ? 'var(--amber, #d97706)'
                      : isLikely
                      ? 'var(--rose, #dc2626)'
                      : isPossibly
                      ? 'var(--amber, #d97706)'
                      : 'var(--emerald, #16a34a)';

                    const statusBg = isVetoedObject
                      ? 'var(--success-bg, #dcfce7)'
                      : hasHighTruforPeakOnFace
                      ? 'var(--warning-bg, #fef3c7)'
                      : isLikely
                      ? 'var(--danger-bg, #fee2e2)'
                      : isPossibly
                      ? 'var(--warning-bg, #fef3c7)'
                      : 'var(--success-bg, #dcfce7)';

                    const statusBorder = isVetoedObject
                      ? '1px solid var(--success-border, #86efac)'
                      : hasHighTruforPeakOnFace
                      ? '1px solid var(--warning-border, #fcd34d)'
                      : isLikely
                      ? '1px solid var(--danger-border, #fca5a5)'
                      : isPossibly
                      ? '1px solid var(--warning-border, #fcd34d)'
                      : '1px solid var(--success-border, #86efac)';

                    const coveragePct = safeToFixed(coverage * 100, 1);

                    return (
                      <div
                        key={`manip-obj-${idx}-${obj.label}`}
                        style={{
                          background: isOverrideTrigger ? 'var(--danger-bg, #fee2e2)' : 'var(--bg-card, #ffffff)',
                          border: isOverrideTrigger ? '2px solid var(--danger-border, #fca5a5)' : statusBorder,
                          boxShadow: isOverrideTrigger ? '0 0 16px rgba(220, 38, 38, 0.15)' : 'none',
                          borderRadius: '12px',
                          padding: '14px 16px',
                          display: 'flex',
                          flexDirection: 'column',
                          gap: '10px'
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 700 }}>
                            <Crosshair size={16} style={{ color: statusFillColor }} />
                            <span style={{ textTransform: 'capitalize', color: 'var(--text-main)' }}>
                              {obj.label}
                            </span>
                            {isVetoedObject ? (
                              <span className="chip" style={{ background: 'var(--success-bg, #dcfce7)', color: 'var(--success-text, #15803d)', border: '1px solid var(--success-border, #86efac)', fontSize: '0.68rem', fontWeight: 800 }}>
                                VETOED FALSE ALARM
                              </span>
                            ) : isOverrideTrigger ? (
                              <span className="chip" style={{ background: 'var(--danger-bg, #fee2e2)', color: 'var(--danger-text, #7f1d1d)', border: '1px solid var(--danger-border, #fca5a5)', fontSize: '0.68rem', fontWeight: 800 }}>
                                OVERRIDE TRIGGER
                              </span>
                            ) : null}
                          </div>
                          {obj.confidence !== undefined && obj.confidence !== null && (
                            <span className="mono" style={{ fontSize: '0.8rem', color: 'var(--cyan-primary)', fontWeight: 700 }}>
                              {safeToFixed(safeNumber(obj.confidence) * 100, 0)}% conf
                            </span>
                          )}
                        </div>

                        {/* Status Badge */}
                        <div style={{
                          background: statusBg,
                          border: statusBorder,
                          borderRadius: '6px',
                          padding: '6px 10px',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          gap: '8px'
                        }}>
                          <span style={{ fontSize: '0.78rem', fontWeight: 700, color: statusColor, lineHeight: 1.4 }}>
                            {isVetoedObject
                              ? 'VETOED (False Alarm)'
                              : hasHighTruforPeakOnFace
                              ? 'TruFor detected strong pixel anomalies on this face, but the total area is too small to override the verdict.'
                              : displayStatus}
                          </span>
                          <span className="mono" style={{ fontSize: '0.82rem', fontWeight: 700, flexShrink: 0 }}>
                            <span style={{ color: 'var(--text-primary, #0f172a)' }}>{coveragePct}%</span>{' '}
                            <span style={{ color: 'var(--text-secondary, #475569)', fontWeight: 600 }}>Coverage</span>
                          </span>
                        </div>

                        {/* Veto Confirmation Note */}
                        {isVetoedObject && (
                          <div style={{
                            fontSize: '0.75rem',
                            color: 'var(--success-text, #15803d)',
                            background: 'var(--success-bg, #dcfce7)',
                            border: '1px solid var(--success-border, #86efac)',
                            borderRadius: '6px',
                            padding: '6px 10px',
                            lineHeight: 1.4,
                            display: 'flex',
                            alignItems: 'center',
                            gap: '6px'
                          }}>
                            <CheckCircle2 size={14} style={{ flexShrink: 0, color: '#16a34a' }} />
                            <span>TruFor detected pixel anomalies, but the Global Authentic Veto confirmed the object is real.</span>
                          </div>
                        )}

                        {/* Coverage Progress Bar */}
                        <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                            <span>Manipulation Mask Overlap</span>
                            <span className="mono">{coveragePct}%</span>
                          </div>
                          <div style={{
                            width: '100%',
                            height: '6px',
                            background: 'var(--neutral-border, #e2e8f0)',
                            borderRadius: '3px',
                            overflow: 'hidden'
                          }}>
                            <div style={{
                              width: `${Math.min(100, Math.max(0, coverage * 100))}%`,
                              height: '100%',
                              background: statusFillColor,
                              transition: 'width 0.3s ease'
                            }} />
                          </div>
                        </div>

                        {/* Bounding Box Coordinates */}
                        <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-dim)', paddingTop: '4px', borderTop: '1px solid var(--border-color, #e2e8f0)' }}>
                          BBox: [{obj.bbox ? obj.bbox.join(', ') : 'N/A'}]
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="standby-card">
                <Smile className="standby-icon" />
                <div className="standby-text">No objects detected by YOLO26m. Try a different image.</div>
              </div>
            )
          ) : isAnalyzed && !isScannable ? (
            <div className="standby-card" style={{ borderColor: 'var(--amber, #f59e0b)' }}>
              <AlertTriangle className="standby-icon" style={{ color: 'var(--amber, #f59e0b)' }} />
              <div className="standby-text" style={{ color: 'var(--amber-text, #92400e)' }}>Media was rejected before object detection.</div>
            </div>
          ) : (
            <div className="standby-card">
              <Crosshair className="standby-icon" />
              <div className="standby-text">Upload media and run analysis to inspect object-level manipulation status.</div>
            </div>
          )}
        </div>
      </div>

      {/* SIMPLIFIED FINDINGS (PLAIN ENGLISH SUMMARY) */}
      {isAnalyzed && isScannable && (
        <div className="col-12" id="simplified-findings-card">
          <div className="glass-card" style={{ background: 'var(--bg-card)', border: '1px solid var(--border-color)' }}>
            <div className="card-title" style={{ justifyContent: 'space-between' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                <FileSearch className="card-title-icon" size={20} />
                <span>Executive Summary & Plain-Language Findings</span>
              </div>
              <span className="chip" style={{ background: 'rgba(8, 145, 178, 0.08)', color: 'var(--cyan-primary)', fontSize: '0.75rem', fontWeight: 700 }}>
                NON-TECHNICAL OVERVIEW
              </span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <div style={{ fontSize: '0.95rem', color: 'var(--text-main)', lineHeight: 1.6, padding: '10px 14px', background: 'var(--bg-tertiary)', borderRadius: '8px', borderLeft: '3px solid var(--cyan-primary)' }}>
                <strong>Key Takeaway:</strong> {analysis.message || 'Analysis complete.'}
              </div>
              {analysis.assessment?.explanation && analysis.assessment.explanation.length > 0 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', marginTop: '4px' }}>
                  {analysis.assessment.explanation.map((exp, idx) => (
                    <div key={`simp-exp-${idx}`} style={{ display: 'flex', alignItems: 'flex-start', gap: '10px', fontSize: '0.88rem', color: 'var(--text-muted)', lineHeight: 1.45 }}>
                      <CheckCircle2 size={16} style={{ color: 'var(--cyan-primary)', flexShrink: 0, marginTop: '3px' }} />
                      <span>{exp}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* COLLAPSIBLE TECHNICAL DETAILS SECTION (SECTIONS 5 - 9) */}
      <CollapsibleSection title="View technical forensics details (for experts)">
        {/* SECTION 5: GLOBAL FORENSICS (PHASE 3 ACTIVE) */}
        {(() => {
          const isLocOverride = analysis?.localization_override_applied ?? analysis?.assessment?.localization_override_applied ?? false;
          const isGlobalOverridden = !isGlobalAuthenticVeto && isLocOverride;

          return (
            <div className="col-12" id="section-5-global-forensics">
              <div className="glass-card">
                <div className="card-title" style={{ justifyContent: 'space-between' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                    <Globe className="card-title-icon" size={20} />
                    <span>5. Global Forensics (Whole-Image Synthetic/AI-Generation Analysis)</span>
                  </div>
                  {forensics?.available && (
                    <span className="chip" style={{ background: 'rgba(99, 102, 241, 0.15)', color: '#818cf8', fontSize: '0.75rem' }}>
                      MODEL: {forensics.model_name} ({forensics.scope})
                    </span>
                  )}
                </div>

                {isAnalyzed && isScannable && forensics?.available ? (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                    {/* Prominent Global Authentic Veto Banner */}
                    {isGlobalAuthenticVeto && (
                      <div
                        style={{
                          background: 'linear-gradient(135deg, rgba(16, 185, 129, 0.16) 0%, rgba(5, 150, 105, 0.08) 100%)',
                          border: '1.5px solid rgba(16, 185, 129, 0.45)',
                          borderRadius: '10px',
                          padding: '12px 16px',
                          display: 'flex',
                          alignItems: 'center',
                          gap: '12px',
                          color: 'var(--success-text, #14532d)'
                        }}
                      >
                        <ShieldCheck size={22} style={{ color: 'var(--emerald)', flexShrink: 0 }} />
                        <div>
                          <div style={{ fontWeight: 800, fontSize: '0.88rem', letterSpacing: '0.04em', color: 'var(--text-main)' }}>
                            GLOBAL AUTHENTIC VETO APPLIED
                          </div>
                          <div style={{ fontSize: '0.82rem', color: 'var(--success-text, #15803d)', marginTop: '2px', lineHeight: 1.4 }}>
                            Global models confirm this media is authentic. Any elevated local or single-frame anomaly has been overridden.
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Prominent Global Model Override Banner */}
                    {isGlobalOverridden && (
                      <div
                        style={{
                          background: 'linear-gradient(135deg, rgba(244, 63, 94, 0.16) 0%, rgba(225, 29, 72, 0.08) 100%)',
                          border: '1.5px solid rgba(244, 63, 94, 0.45)',
                          borderRadius: '10px',
                          padding: '12px 16px',
                          display: 'flex',
                          alignItems: 'center',
                          gap: '12px',
                          color: '#fda4af'
                        }}
                      >
                        <ShieldAlert size={22} style={{ color: 'var(--rose)', flexShrink: 0 }} />
                        <div>
                          <div style={{ fontWeight: 800, fontSize: '0.88rem', letterSpacing: '0.04em', color: 'var(--text-main)' }}>
                            GLOBAL MODEL OVERRIDDEN BY LOCALIZATION EVIDENCE
                          </div>
                          <div style={{ fontSize: '0.8rem', color: 'var(--rose)', marginTop: '2px', lineHeight: 1.4 }}>
                            The global semantic model estimated this image as authentic, but pixel-level localization detected manipulation. The final verdict is LIKELY_MANIPULATED.
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Prominent TruFor Local Forensic Safety Override Banner */}
                    {isTruForSafetyOverride && !isGlobalOverridden && (
                      <div
                        style={{
                          background: 'linear-gradient(135deg, rgba(245, 158, 11, 0.16) 0%, rgba(217, 119, 6, 0.08) 100%)',
                          border: '1.5px solid rgba(245, 158, 11, 0.55)',
                          borderRadius: '10px',
                          padding: '12px 16px',
                          display: 'flex',
                          alignItems: 'center',
                          gap: '12px',
                          color: '#fbbf24'
                        }}
                      >
                        <AlertTriangle size={22} style={{ color: 'var(--amber, #f59e0b)', flexShrink: 0 }} />
                        <div>
                          <div style={{ fontWeight: 800, fontSize: '0.88rem', letterSpacing: '0.04em', color: 'var(--text-main, #0f172a)' }}>
                            FORENSIC OVERRIDE APPLIED
                          </div>
                          <div style={{ fontSize: '0.82rem', color: 'var(--amber-text, #b45309)', marginTop: '2px', lineHeight: 1.4 }}>
                            <strong>Forensic Override Applied:</strong> TruFor detected strong manipulation evidence that contradicts the global verdict. The system has elevated the verdict based on localized pixel anomalies.
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Main Forensic Verdict Banner */}
                    <div
                      className="alert-banner"
                      style={{
                        background:
                          isGlobalAuthenticVeto
                            ? 'rgba(16, 185, 129, 0.12)'
                            : forensics.classification === 'UNKNOWN_SYNTHESIS'
                            ? 'rgba(168, 85, 247, 0.15)'
                            : forensics.classification === 'LIKELY_AI_GENERATED'
                            ? 'rgba(244, 63, 94, 0.12)'
                            : forensics.classification === 'LIKELY_AUTHENTIC'
                            ? 'rgba(16, 185, 129, 0.12)'
                            : 'rgba(245, 158, 11, 0.12)',
                        borderColor:
                          isGlobalAuthenticVeto
                            ? 'rgba(16, 185, 129, 0.35)'
                            : forensics.classification === 'UNKNOWN_SYNTHESIS'
                            ? 'rgba(168, 85, 247, 0.45)'
                            : forensics.classification === 'LIKELY_AI_GENERATED'
                            ? 'rgba(244, 63, 94, 0.35)'
                            : forensics.classification === 'LIKELY_AUTHENTIC'
                            ? 'rgba(16, 185, 129, 0.35)'
                            : 'rgba(245, 158, 11, 0.35)',
                        margin: 0
                      }}
                    >
                      {isGlobalAuthenticVeto ? (
                        <ShieldCheck size={24} style={{ color: 'var(--emerald)', flexShrink: 0 }} />
                      ) : forensics.classification === 'UNKNOWN_SYNTHESIS' ? (
                        <ShieldAlert size={24} style={{ color: '#c084fc', flexShrink: 0 }} />
                      ) : forensics.classification === 'LIKELY_AI_GENERATED' ? (
                        <ShieldAlert size={24} style={{ color: 'var(--rose)', flexShrink: 0 }} />
                      ) : forensics.classification === 'LIKELY_AUTHENTIC' ? (
                        <ShieldCheck size={24} style={{ color: 'var(--emerald)', flexShrink: 0 }} />
                      ) : (
                        <HelpCircle size={24} style={{ color: 'var(--amber)', flexShrink: 0 }} />
                      )}
                      <div style={{ width: '100%' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                            <span style={{ fontSize: '1.05rem', fontWeight: 800, letterSpacing: '0.04em', color: isGlobalAuthenticVeto ? 'var(--emerald, #10b981)' : undefined }}>
                              ASSESSMENT: {isGlobalAuthenticVeto ? 'LIKELY AUTHENTIC' : (safeReplace(forensics?.classification, /_/g, ' ') || 'UNKNOWN')}
                            </span>
                            {isGlobalAuthenticVeto ? (
                              <span
                                className="chip"
                                style={{
                                  background: 'rgba(16, 185, 129, 0.2)',
                                  color: 'var(--success-text, #15803d)',
                                  border: '1px solid rgba(16, 185, 129, 0.45)',
                                  fontSize: '0.72rem',
                                  fontWeight: 800
                                }}
                              >
                                VETO APPLIED
                              </span>
                            ) : isGlobalOverridden ? (
                              <span
                                className="chip"
                                style={{
                                  background: 'rgba(244, 63, 94, 0.25)',
                                  color: '#fda4af',
                                  border: '1px solid rgba(244, 63, 94, 0.5)',
                                  fontSize: '0.72rem',
                                  fontWeight: 800
                                }}
                              >
                                OVERRIDDEN
                              </span>
                            ) : null}
                            {!isGlobalAuthenticVeto && forensics.classification === 'UNKNOWN_SYNTHESIS' && (
                              <span 
                                className="chip" 
                                title="This image is outside the model's training distribution. The AI generator is unknown. Do not trust the authenticity verdict blindly."
                                style={{ 
                                  background: 'rgba(168, 85, 247, 0.25)', 
                                  color: '#d8b4fe', 
                                  border: '1px solid rgba(168, 85, 247, 0.5)', 
                                  fontSize: '0.72rem', 
                                  fontWeight: 700,
                                  cursor: 'help'
                                }}
                              >
                                OOD SAFETY GATED
                              </span>
                            )}
                          </div>
                          <span className="mono" style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                            Confidence: {forensics.reliability} ({safeToFixed(forensics.confidence * 100, 1)}%)
                          </span>
                        </div>
                        <div style={{ fontSize: '0.85rem', marginTop: '4px', color: isGlobalAuthenticVeto ? 'var(--success-text, #15803d)' : isGlobalOverridden ? '#fca5a5' : 'var(--text-muted)' }}>
                          {isGlobalAuthenticVeto
                            ? 'Overridden by Global Authentic Veto.'
                            : isGlobalOverridden
                            ? 'The global semantic model estimated this image as authentic, but pixel-level localization detected manipulation. The final verdict is LIKELY_MANIPULATED.'
                            : forensics.classification === 'UNKNOWN_SYNTHESIS'
                            ? 'Suspected unconditional GAN or modern diffusion synthesis outside training distribution. Gated safely.'
                            : 'Evaluated across whole image using deep visual representations.'}
                        </div>
                      </div>
                    </div>

                    {/* Metrics Grid */}
                    <div className="metrics-grid" style={{ marginTop: 0 }}>
                      <div className="metric-item">
                        <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                          <span className="metric-label">AI-Generated Probability</span>
                          {isGlobalAuthenticVeto ? (
                            <span
                              title="Note: High synthetic probability is likely due to studio broadcast compression. Overridden by the Global Authentic Veto."
                              style={{ cursor: 'help', display: 'inline-flex', alignItems: 'center', color: '#d97706' }}
                            >
                              <Info size={13} />
                            </span>
                          ) : isGlobalOverridden && (
                            <span
                              title="Raw global model score (UnivFD) before override. Not used as final verdict."
                              style={{ cursor: 'help', display: 'inline-flex', alignItems: 'center', color: '#fbbf24' }}
                            >
                              <Info size={13} />
                            </span>
                          )}
                        </div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                          <span className="metric-value mono" style={{ color: isGlobalAuthenticVeto ? 'var(--warning-text, #92400e)' : 'var(--rose)' }}>
                            {safeToFixed(forensics.synthetic_probability * 100, 1)}%
                          </span>
                          {isGlobalAuthenticVeto ? (
                            <span
                              className="chip"
                              title="Note: High synthetic probability is likely due to studio broadcast compression. Overridden by the Global Authentic Veto."
                              style={{ fontSize: '0.65rem', background: 'var(--warning-bg, #fef3c7)', color: 'var(--warning-text, #92400e)', border: '1px solid var(--warning-border, #fcd34d)', padding: '1px 5px', fontWeight: 700 }}
                            >
                              VETO OVERRIDDEN
                            </span>
                          ) : isGlobalOverridden && (
                            <span
                              className="chip"
                              title="Raw global model score (UnivFD) before localization override. Not used as final verdict."
                              style={{ fontSize: '0.65rem', background: 'rgba(245, 158, 11, 0.2)', color: '#fbbf24', padding: '1px 5px', fontWeight: 700 }}
                            >
                              RAW (OVERRIDDEN)
                            </span>
                          )}
                        </div>
                        {isGlobalAuthenticVeto && (
                          <div
                            style={{
                              fontSize: '0.72rem',
                              color: 'var(--warning-text, #92400e)',
                              background: 'var(--warning-bg, #fef3c7)',
                              border: '1px solid var(--warning-border, #fcd34d)',
                              borderRadius: '6px',
                              padding: '5px 8px',
                              marginTop: '6px',
                              lineHeight: 1.35,
                              display: 'flex',
                              alignItems: 'flex-start',
                              gap: '5px'
                            }}
                            title="Note: High synthetic probability is likely due to studio broadcast compression. Overridden by the Global Authentic Veto."
                          >
                            <Info size={13} style={{ flexShrink: 0, marginTop: '2px', color: '#d97706' }} />
                            <span>Note: High synthetic probability is likely due to studio broadcast compression. Overridden by the Global Authentic Veto.</span>
                          </div>
                        )}
                      </div>

                      <div className="metric-item">
                        <span className="metric-label">Authenticity Likelihood</span>
                        <span className="metric-value mono" style={{ color: 'var(--emerald)' }}>
                          {safeToFixed(forensics.authentic_probability * 100, 1)}%
                        </span>
                      </div>

                      <div className="metric-item">
                        <span className="metric-label">Confidence Tier</span>
                        <span className="metric-value mono" style={{ color: 'var(--cyan-primary)' }}>
                          {forensics.reliability}
                        </span>
                      </div>

                      <div className="metric-item">
                        <span className="metric-label">Evaluation Scope</span>
                        <span className="metric-value mono">WHOLE IMAGE</span>
                      </div>

                      <div className="metric-item">
                        <span className="metric-label">Inference Duration</span>
                        <span className="metric-value mono">
                          {forensics.processing_time_ms ? `${forensics.processing_time_ms} ms` : 'N/A'}
                        </span>
                      </div>
                    </div>

                    {/* Visual Confidence & AI Probability Meter */}
                    <ConfidenceMeter
                      score={safeNumber(forensics.synthetic_probability, 0.5)}
                      label="Global Image AI-Generated Probability"
                    />

                    {/* Explainability & Limitations Notice */}
                    <div className="alert-banner info" style={{ margin: 0, padding: '12px 16px' }}>
                      <Info size={18} style={{ flexShrink: 0 }} />
                      <div style={{ fontSize: '0.82rem' }}>
                        <strong>Scope & Explainability:</strong> This result represents a whole-image forensic synthetic assessment.
                        {isGlobalOverridden
                          ? ' Note that localized pixel-level manipulation findings (Section 4.5 & 6) have overridden this global score for the final verdict.'
                          : ' Localized manipulation detection is available in Sections 4.5 and 6.'}
                      </div>
                    </div>
                  </div>
                ) : isAnalyzed && isScannable ? (
                  <div className="standby-card">
                    <Clock className="standby-icon" />
                    <div className="standby-text">Global forensic analysis running or unavailable.</div>
                  </div>
                ) : (
                  <div className="standby-card">
                    <Globe className="standby-icon" />
                    <div className="standby-text">Awaiting media validation</div>
                  </div>
                )}
              </div>
            </div>
          );
        })()}

      {/* SECTION 6: LOCAL FORENSICS & PIXEL LOCALIZATION (PHASE 4 ACTIVE) */}
      <div className="col-12">
        <div className="glass-card">
          <div className="card-title" style={{ justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <Grid className="card-title-icon" size={20} />
              <span>6. Local Forensics (Pixel Manipulation Localization & Anomaly Heatmap — TruFor)</span>
            </div>
            {localForensics?.available && localForensics.status === 'SUCCESS' && (
              <span className="chip" style={{ background: 'var(--danger-bg, #fee2e2)', color: 'var(--danger-text, #7f1d1d)', border: '1px solid var(--danger-border, #fca5a5)', fontSize: '0.75rem', fontWeight: 700 }}>
                MODEL: {localForensics.model_name} | {localForensics.suspicious_regions.length} REGIONS DETECTED
              </span>
            )}
          </div>

          {isAnalyzed && isScannable && localForensics?.available && localForensics.status === 'SUCCESS' ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
              {/* Multi-mode Interactive Artifact Viewer */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', background: 'var(--bg-card, #ffffff)', padding: '16px', borderRadius: '12px', border: '1px solid var(--border-color, #e2e8f0)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px' }}>
                  <div style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--text-main)', display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <Info size={16} style={{ color: 'var(--cyan-primary)' }} />
                    <span>Interactive Localization Layer:</span>
                  </div>

                  {/* Viewer Toggle Buttons */}
                  <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                    {(['overlay', 'heatmap', 'mask', 'reliability'] as const).map((mode) => (
                      <button
                        key={mode}
                        className={`chip ${forensicView === mode ? 'chip-scannable' : ''}`}
                        onClick={() => setForensicView(mode)}
                        style={{
                          cursor: 'pointer',
                          textTransform: 'uppercase',
                          fontWeight: 700,
                          fontSize: '0.75rem',
                          background: forensicView === mode ? 'var(--cyan-primary)' : 'var(--bg-tertiary, #f1f5f9)',
                          color: forensicView === mode ? '#ffffff' : 'var(--text-secondary, #475569)',
                          border: '1px solid var(--border-color, #e2e8f0)',
                          padding: '4px 10px',
                          borderRadius: '6px',
                          transition: 'all 0.2s ease'
                        }}
                      >
                        {mode === 'overlay' && 'Blend Overlay'}
                        {mode === 'heatmap' && 'Continuous Heatmap'}
                        {mode === 'mask' && 'Binary Mask'}
                        {mode === 'reliability' && 'Reliability Map'}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Rendered Visual Artifact Display */}
                <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', minHeight: '260px', maxHeight: '420px', background: 'rgba(0,0,0,0.4)', borderRadius: '8px', overflow: 'hidden', border: '1px solid rgba(255,255,255,0.08)' }}>
                  {(() => {
                    const artifactMap = {
                      overlay: localForensics.artifacts?.overlay_url,
                      heatmap: localForensics.artifacts?.heatmap_url,
                      mask: localForensics.artifacts?.mask_url,
                      reliability: localForensics.artifacts?.reliability_url,
                    };
                    const targetUrl = artifactMap[forensicView] || localForensics.artifacts?.heatmap_url || localForensics.artifacts?.overlay_url;

                    if (!targetUrl) {
                      return (
                        <div style={{ padding: '24px', textAlign: 'center', color: '#94a3b8' }}>
                          <Grid size={36} style={{ margin: '0 auto 8px', opacity: 0.6 }} />
                          <div style={{ fontWeight: 600, fontSize: '0.9rem' }}>Forensic Heatmap Preview Unavailable</div>
                          <div style={{ fontSize: '0.75rem', marginTop: '4px', opacity: 0.8 }}>
                            {localForensics.suspicious_regions.length} suspicious region(s) detected. Artifacts could not be loaded from server.
                          </div>
                        </div>
                      );
                    }

                    return (
                      <img
                        src={resolveArtifactUrl(targetUrl)}
                        alt={`Forensic ${forensicView}`}
                        style={{ maxWidth: '100%', maxHeight: '400px', objectFit: 'contain' }}
                        onError={(e) => {
                          const el = e.currentTarget;
                          const fallbackUrl = localForensics.artifacts?.heatmap_url;
                          if (fallbackUrl && el.src !== resolveArtifactUrl(fallbackUrl)) {
                            el.src = resolveArtifactUrl(fallbackUrl);
                          }
                        }}
                      />
                    );
                  })()}
                </div>
              </div>

              {/* Local Metrics Grid */}
              <div className="metrics-grid" style={{ marginTop: 0 }}>
                <div className="metric-item">
                  <span className="metric-label" style={{ color: '#64748b' }}>Strongest Sign of Tampering</span>
                  <span className="metric-value mono" style={{ color: (localForensics.max_manipulation_score ?? 0) >= 0.50 ? '#991b1b' : '#15803d' }}>
                    {localForensics.max_manipulation_score !== undefined && localForensics.max_manipulation_score !== null
                      ? `${safeToFixed(localForensics.max_manipulation_score * 100, 1)}%`
                      : 'N/A'}
                  </span>
                </div>

                <div className="metric-item">
                  <span className="metric-label" style={{ color: '#64748b' }}>Mean Manipulation Evidence</span>
                  <span className="metric-value mono" style={{ color: '#0f172a' }}>
                    {localForensics.mean_manipulation_score !== undefined && localForensics.mean_manipulation_score !== null
                      ? `${safeToFixed(localForensics.mean_manipulation_score * 100, 1)}%`
                      : 'N/A'}
                  </span>
                </div>

                <div className="metric-item">
                  <span className="metric-label" style={{ color: '#64748b' }}>Localization Reliability</span>
                  <span className="metric-value mono" style={{ color: localForensics.reliability_tier === 'HIGH' ? '#15803d' : (localForensics.reliability_tier === 'MEDIUM' ? '#92400e' : '#991b1b') }}>
                    {localForensics.reliability_tier} ({safeToFixed((localForensics.reliability_score ?? 0) * 100, 1)}%)
                  </span>
                </div>

                <div className="metric-item">
                  <span className="metric-label" style={{ color: '#64748b' }}>Suspicious Anomaly Regions</span>
                  <span className="metric-value mono" style={{ color: localForensics.suspicious_regions.length > 0 ? '#991b1b' : '#15803d' }}>
                    {localForensics.suspicious_regions.length} REGIONS
                  </span>
                </div>

                <div className="metric-item">
                  <span className="metric-label" style={{ color: '#64748b' }}>Inference Time</span>
                  <span className="metric-value mono" style={{ color: '#0f172a' }}>
                    {localForensics.processing_time_ms ? `${localForensics.processing_time_ms} ms` : 'N/A'}
                  </span>
                </div>
              </div>

              {/* Suspicious Anomaly Regions Breakdown */}
              {localForensics.suspicious_regions.length > 0 && (
                <div style={{ background: 'var(--bg-tertiary, #f1f5f9)', padding: '14px 16px', borderRadius: '10px', border: '1px solid var(--border-color, #e2e8f0)' }}>
                  <div style={{ fontWeight: 700, fontSize: '0.85rem', marginBottom: '10px', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <ShieldAlert size={16} style={{ color: 'var(--rose)' }} />
                    <span>Extracted Suspicious Manipulation Regions ({localForensics.suspicious_regions.length}):</span>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(240px, 1fr))', gap: '10px' }}>
                    {localForensics.suspicious_regions.map((region) => (
                      <div
                        key={`region-${region.region_id}`}
                        style={{
                          background: 'var(--bg-card, #ffffff)',
                          border: '1px solid var(--border-color, #e2e8f0)',
                          borderRadius: '8px',
                          padding: '10px 12px',
                          fontSize: '0.8rem',
                          display: 'flex',
                          flexDirection: 'column',
                          gap: '4px'
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                          <span style={{ fontWeight: 700, color: 'var(--rose)' }}>Suspicious Region #{region.region_id}</span>
                          <span className="chip" style={{ fontSize: '0.7rem', background: region.evidence_level === 'HIGH' ? 'var(--danger-bg, #fee2e2)' : 'var(--warning-bg, #fef3c7)', color: region.evidence_level === 'HIGH' ? 'var(--danger-text, #7f1d1d)' : 'var(--warning-text, #78350f)', border: `1px solid ${region.evidence_level === 'HIGH' ? 'var(--danger-border, #fca5a5)' : 'var(--warning-border, #fcd34d)'}` }}>
                            {region.evidence_level} EVIDENCE
                          </span>
                        </div>
                        <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                          BBox: [{region.bbox.join(', ')}] | Area: {region.area_pixels} px
                        </div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '4px', fontSize: '0.75rem' }}>
                          <span>Peak Evidence: <strong style={{ color: '#991b1b' }}>{safeToFixed(region.peak_manipulation_score * 100, 1)}%</strong></span>
                          <span>Mean: {safeToFixed(region.mean_manipulation_score * 100, 1)}%</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Subject-Level Forensic Overlap Association */}
              {localForensics.subject_associations.length > 0 && (
                <div style={{ background: 'var(--bg-tertiary, #f1f5f9)', padding: '14px 16px', borderRadius: '10px', border: '1px solid var(--border-color, #e2e8f0)' }}>
                  <div style={{ fontWeight: 700, fontSize: '0.85rem', marginBottom: '10px', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <Users size={16} style={{ color: 'var(--cyan-primary)' }} />
                    <span>Subject-Level Forensic Anomaly Overlap:</span>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    {localForensics.subject_associations.map((assoc) => (
                      <div
                        key={`assoc-${assoc.subject_id}`}
                        style={{
                          background: 'var(--bg-card, #ffffff)',
                          border: '1px solid var(--border-color, #e2e8f0)',
                          borderRadius: '8px',
                          padding: '8px 12px',
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          fontSize: '0.8rem',
                          flexWrap: 'wrap',
                          gap: '6px'
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                          {getCategoryIcon(assoc.category)}
                          <span style={{ fontWeight: 600, textTransform: 'capitalize', color: '#0f172a' }}>
                            {assoc.class_name} #{assoc.subject_id}
                          </span>
                        </div>

                        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                          <span className="mono" style={{ color: '#334155' }}>
                            Overlap: {safeToFixed(assoc.overlap_percentage, 1)}% ({assoc.overlap_area_pixels} px)
                          </span>
                          <span className="chip" style={{ fontSize: '0.7rem', background: assoc.local_evidence_level === 'HIGH' ? 'var(--danger-bg, #fee2e2)' : 'var(--neutral-bg, #f1f5f9)', color: assoc.local_evidence_level === 'HIGH' ? 'var(--danger-text, #7f1d1d)' : 'var(--neutral-text, #475569)', border: `1px solid ${assoc.local_evidence_level === 'HIGH' ? 'var(--danger-border, #fca5a5)' : 'var(--neutral-border, #e2e8f0)'}` }}>
                            {assoc.local_evidence_level}
                          </span>
                        </div>

                        <div style={{ width: '100%', fontSize: '0.75rem', color: 'var(--text-dim)', fontStyle: 'italic' }}>
                          {assoc.interpretation}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : isAnalyzed && isScannable && localForensics?.status === 'MODEL_UNAVAILABLE' ? (
            <div className="standby-card">
              <AlertCircle className="standby-icon" style={{ color: 'var(--amber)' }} />
              <div className="standby-text">Local Forensics (TruFor) is currently unavailable — model weights not found.</div>
            </div>
          ) : isAnalyzed && isScannable ? (
            <div className="standby-card">
              <Clock className="standby-icon" />
              <div className="standby-text">Local forensic manipulation analysis running or in standby.</div>
            </div>
          ) : (
            <div className="standby-card">
              <Grid className="standby-icon" />
              <div className="standby-text">Awaiting media validation</div>
            </div>
          )}
        </div>
      </div>

      {/* SECTION: FREQUENCY-DOMAIN FORENSIC ANALYSIS (PHASE 14 ACTIVE) */}
      <div className="col-12">
        <div className="glass-card">
          <div className="card-title" style={{ justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <Cpu className="card-title-icon" size={20} />
              <span>7. Frequency-Domain Forensics (2D Block DCT & Spectral Anomaly Detection)</span>
            </div>
            {frequencyForensics?.available && frequencyForensics.status === 'SUCCESS' && (
              <span className="chip" style={{ background: 'rgba(168, 85, 247, 0.15)', color: '#c084fc', fontSize: '0.75rem' }}>
                MODEL: {frequencyForensics.model_name} | {frequencyForensics.grid_artifact_detected ? 'GRID ARTIFACT DETECTED' : 'SPECTRAL CLEAN'}
              </span>
            )}
          </div>

          {isAnalyzed && isScannable && frequencyForensics?.available && frequencyForensics.status === 'SUCCESS' ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
              <div
                style={{
                  background: 'var(--bg-card, #ffffff)',
                  border: '1px solid var(--border-color, #e2e8f0)',
                  borderRadius: '12px',
                  padding: '16px 20px',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '16px',
                  boxShadow: 'var(--shadow-sm)'
                }}
              >
                {frequencyForensics.frequency_score >= 0.50 ? (
                  <ShieldAlert size={28} style={{ color: 'var(--rose)', flexShrink: 0 }} />
                ) : (
                  <ShieldCheck size={28} style={{ color: 'var(--emerald)', flexShrink: 0 }} />
                )}
                <div style={{ width: '100%' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap' }}>
                    <span style={{ fontSize: '1.05rem', fontWeight: 800, letterSpacing: '0.04em' }}>
                      SPECTRAL ANOMALY: {safeToFixed(frequencyForensics.frequency_score * 100, 1)}% (CALIBRATED: {safeToFixed((frequencyForensics.calibrated_score ?? frequencyForensics.frequency_score) * 100, 1)}%)
                    </span>
                    <span className="mono" style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                      Reliability: {frequencyForensics.reliability} ({safeToFixed(frequencyForensics.confidence * 100, 1)}%)
                    </span>
                  </div>
                  <div style={{ fontSize: '0.85rem', marginTop: '4px', color: 'var(--text-muted)' }}>
                    Evaluated across 8x8 orthonormal 2D DCT sub-bands to detect GAN upsampling & compression artifacts.
                  </div>
                </div>
              </div>

              {/* Spectral Bands & Metric Grid */}
              <div className="metrics-grid" style={{ marginTop: 0 }}>
                <div className="metric-item">
                  <span className="metric-label">Raw Anomaly Score</span>
                  <span className="metric-value mono" style={{ color: frequencyForensics.frequency_score >= 0.50 ? 'var(--rose)' : 'var(--emerald)' }}>
                    {safeToFixed(frequencyForensics.frequency_score * 100, 1)}%
                  </span>
                </div>

                <div className="metric-item">
                  <span className="metric-label">Periodic 8x8 Grid Artifact</span>
                  <span className="metric-value mono" style={{ color: frequencyForensics.grid_artifact_detected ? 'var(--rose)' : 'var(--emerald)' }}>
                    {frequencyForensics.grid_artifact_detected ? 'DETECTED' : 'NOT DETECTED'}
                  </span>
                </div>

                <div className="metric-item">
                  <span className="metric-label">Low-Band Energy Ratio</span>
                  <span className="metric-value mono" style={{ color: 'var(--cyan-primary)' }}>
                    {frequencyForensics.spectral_bands?.low_band !== undefined && frequencyForensics.spectral_bands?.low_band !== null ? `${safeToFixed(frequencyForensics.spectral_bands.low_band * 100, 1)}%` : 'N/A'}
                  </span>
                </div>

                <div className="metric-item">
                  <span className="metric-label">Mid-Band Energy Ratio</span>
                  <span className="metric-value mono" style={{ color: 'var(--amber)' }}>
                    {frequencyForensics.spectral_bands?.mid_band !== undefined && frequencyForensics.spectral_bands?.mid_band !== null ? `${safeToFixed(frequencyForensics.spectral_bands.mid_band * 100, 1)}%` : 'N/A'}
                  </span>
                </div>

                <div className="metric-item">
                  <span className="metric-label">High-Band Residual Energy</span>
                  <span className="metric-value mono" style={{ color: 'var(--rose)' }}>
                    {frequencyForensics.spectral_bands?.high_band !== undefined && frequencyForensics.spectral_bands?.high_band !== null ? `${safeToFixed(frequencyForensics.spectral_bands.high_band * 100, 1)}%` : 'N/A'}
                  </span>
                </div>
              </div>
            </div>
          ) : isAnalyzed && isScannable && frequencyForensics?.status === 'MODEL_UNAVAILABLE' ? (
            <div className="standby-card">
              <AlertCircle className="standby-icon" style={{ color: 'var(--amber)' }} />
              <div className="standby-text">Frequency Forensics model is currently unavailable — model weights not found.</div>
            </div>
          ) : isAnalyzed && isScannable ? (
            <div className="standby-card">
              <Clock className="standby-icon" />
              <div className="standby-text">Frequency forensic analysis running or in standby.</div>
            </div>
          ) : (
            <div className="standby-card">
              <Cpu className="standby-icon" />
              <div className="standby-text">Awaiting media validation</div>
            </div>
          )}
        </div>
      </div>

      {/* SECTION 8: VIDEO TEMPORAL FORENSIC ANALYSIS & TIMELINE */}
      <div className="col-12">
        <div className="glass-card">
          <div className="card-title" style={{ justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <Film className="card-title-icon" size={20} />
              <span>7. Video Temporal Forensic Analysis & Anomaly Timeline</span>
            </div>
            {analysis?.temporal_forensics?.available && (
              <span className="chip" style={{ background: 'rgba(56, 189, 248, 0.1)', color: 'var(--cyan-primary)', fontSize: '0.75rem' }}>
                {analysis.temporal_forensics.analyzed_frames} FRAMES ANALYZED | {analysis.temporal_forensics.subject_tracks.length} TRACKS | {analysis.temporal_forensics.temporal_consistency}
              </span>
            )}
          </div>

          {analysis?.media_type === 'video' && analysis.temporal_forensics?.available ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
              {/* Top Metrics Row */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '12px' }}>
                <div style={{ background: 'var(--bg-card, #ffffff)', border: '1px solid var(--border-color, #e2e8f0)', borderRadius: '10px', padding: '12px 14px', boxShadow: 'var(--shadow-sm)' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary, #475569)', textTransform: 'uppercase', marginBottom: '4px', fontWeight: 600 }}>
                    Temporal Synthetic Mean (UnivFD)
                  </div>
                  <div className="mono" style={{ fontSize: '1.25rem', fontWeight: 800, color: (analysis.temporal_forensics.global_temporal_mean || 0) >= 0.65 ? 'var(--rose, #dc2626)' : 'var(--emerald, #16a34a)' }}>
                    {analysis.temporal_forensics.global_temporal_mean !== null && analysis.temporal_forensics.global_temporal_mean !== undefined
                      ? `${safeToFixed(analysis.temporal_forensics.global_temporal_mean * 100, 1)}%`
                      : 'N/A'}
                  </div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-dim, #64748b)' }}>
                    Peak: {analysis.temporal_forensics.global_temporal_max !== null && analysis.temporal_forensics.global_temporal_max !== undefined ? `${safeToFixed(analysis.temporal_forensics.global_temporal_max * 100, 1)}%` : 'N/A'} | {analysis.temporal_forensics.global_suspicious_frame_count} suspicious frames
                  </div>
                </div>

                <div style={{ background: 'var(--bg-card, #ffffff)', border: '1px solid var(--border-color, #e2e8f0)', borderRadius: '10px', padding: '12px 14px', boxShadow: 'var(--shadow-sm)' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary, #475569)', textTransform: 'uppercase', marginBottom: '4px', fontWeight: 600 }}>
                    Local Temporal Forgery Score (TruFor)
                  </div>
                  <div className="mono" style={{ fontSize: '1.25rem', fontWeight: 800, color: ((analysis.temporal_forensics.local_temporal_mean_forgery_score ?? analysis.temporal_forensics.local_temporal_mean_integrity) || 0) >= 0.50 ? 'var(--rose, #dc2626)' : 'var(--emerald, #16a34a)' }}>
                    {analysis.temporal_forensics.local_temporal_mean_forgery_score !== null && analysis.temporal_forensics.local_temporal_mean_forgery_score !== undefined
                      ? `${safeToFixed(analysis.temporal_forensics.local_temporal_mean_forgery_score * 100, 1)}%`
                      : (analysis.temporal_forensics.local_temporal_mean_integrity !== null && analysis.temporal_forensics.local_temporal_mean_integrity !== undefined
                          ? `${safeToFixed(analysis.temporal_forensics.local_temporal_mean_integrity * 100, 1)}%`
                          : 'N/A')}
                  </div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-dim, #64748b)' }}>
                    Peak local evidence: {analysis.temporal_forensics.local_max_peak_evidence !== null && analysis.temporal_forensics.local_max_peak_evidence !== undefined ? `${safeToFixed(analysis.temporal_forensics.local_max_peak_evidence * 100, 1)}%` : 'N/A'}
                  </div>
                </div>

                <div style={{ background: 'var(--bg-card, #ffffff)', border: '1px solid var(--border-color, #e2e8f0)', borderRadius: '10px', padding: '12px 14px', boxShadow: 'var(--shadow-sm)' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary, #475569)', textTransform: 'uppercase', marginBottom: '4px', fontWeight: 600 }}>
                    Anomaly Behavior & Consistency
                  </div>
                  <div style={{ fontSize: '1.05rem', fontWeight: 700, color: analysis.temporal_forensics.anomaly_behavior === 'PERSISTENT' ? 'var(--rose, #dc2626)' : (analysis.temporal_forensics.anomaly_behavior === 'INTERMITTENT' ? 'var(--amber, #d97706)' : 'var(--emerald, #16a34a)') }}>
                    {analysis.temporal_forensics.anomaly_behavior}
                  </div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-dim, #64748b)' }}>
                    Trajectory: {analysis.temporal_forensics.temporal_consistency} ({safeToFixed(analysis.temporal_forensics.local_suspicious_frame_pct, 1)}% local anom.)
                  </div>
                </div>

                <div style={{ background: 'var(--bg-card, #ffffff)', border: '1px solid var(--border-color, #e2e8f0)', borderRadius: '10px', padding: '12px 14px', boxShadow: 'var(--shadow-sm)' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary, #475569)', textTransform: 'uppercase', marginBottom: '4px', fontWeight: 600 }}>
                    Frame Sampling Summary
                  </div>
                  <div className="mono" style={{ fontSize: '1.1rem', fontWeight: 700, color: 'var(--cyan-primary)' }}>
                    {analysis.temporal_forensics.analyzed_frames} / {analysis.temporal_forensics.total_sampled_frames} Analyzed
                  </div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-dim, #64748b)' }}>
                    Rate: ~{safeToFixed(analysis.temporal_forensics.sampling_rate_fps, 1)} FPS | Failed: {analysis.temporal_forensics.failed_frames}
                  </div>
                </div>
              </div>

              {/* Chronological Timeline Strip */}
              <div style={{ background: 'var(--bg-card, #ffffff)', border: '1px solid var(--border-color, #e2e8f0)', borderRadius: '12px', padding: '16px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
                  <span style={{ fontSize: '0.85rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--text-muted)' }}>
                    Temporal Anomaly Timeline (Chronological Frame Inspection)
                  </span>
                  <div style={{ display: 'flex', gap: '12px', fontSize: '0.75rem' }}>
                    <span style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                      <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: 'var(--emerald)' }}></span> Normal
                    </span>
                    <span style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                      <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: 'var(--rose)' }}></span> Anomaly
                    </span>
                    <span style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                      <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: 'var(--text-dim)' }}></span> Unavailable
                    </span>
                  </div>
                </div>

                {/* Horizontal Timeline Bar */}
                <div style={{ display: 'flex', gap: '6px', overflowX: 'auto', paddingBottom: '8px' }}>
                  {analysis.temporal_forensics.timeline.map((tp) => (
                    <div
                      key={`tp-${tp.frame_index}`}
                      style={{
                        minWidth: '70px',
                        background: tp.status === 'ANOMALY' ? 'rgba(244, 63, 94, 0.15)' : (tp.status === 'UNAVAILABLE' ? 'rgba(255,255,255,0.03)' : 'rgba(16, 185, 129, 0.1)'),
                        border: `1px solid ${tp.status === 'ANOMALY' ? 'rgba(244, 63, 94, 0.4)' : (tp.status === 'UNAVAILABLE' ? 'rgba(255,255,255,0.1)' : 'rgba(16, 185, 129, 0.3)')}`,
                        borderRadius: '8px',
                        padding: '8px 6px',
                        textAlign: 'center',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: '4px'
                      }}
                    >
                      <span className="mono" style={{ fontSize: '0.7rem', color: 'var(--text-dim)' }}>
                        {safeToFixed(tp.timestamp_sec, 1)}s
                      </span>
                      <span
                        className="mono"
                        style={{
                          fontSize: '0.75rem',
                          fontWeight: 700,
                          color: tp.status === 'ANOMALY' ? 'var(--rose)' : (tp.status === 'UNAVAILABLE' ? 'var(--text-dim)' : 'var(--emerald)')
                        }}
                      >
                        #{tp.frame_index}
                      </span>
                      <span
                        className="chip"
                        style={{
                          fontSize: '0.65rem',
                          padding: '2px 4px',
                          background: tp.status === 'ANOMALY' ? 'rgba(244, 63, 94, 0.3)' : 'rgba(255,255,255,0.05)',
                          color: tp.status === 'ANOMALY' ? 'var(--rose)' : 'var(--text-muted)'
                        }}
                      >
                        {tp.status}
                      </span>
                    </div>
                  ))}
                </div>

                <div style={{ marginTop: '10px', fontSize: '0.75rem', color: 'var(--text-dim)', fontStyle: 'italic' }}>
                  * Anomaly markers indicate observed forensic evidence requiring interpretation; they are not definitive proof of manipulation.
                </div>
              </div>

              {/* Tracked Subjects Breakdown */}
              {analysis.temporal_forensics.subject_tracks.length > 0 && (
                <div>
                  <div style={{ fontSize: '0.85rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: '8px' }}>
                    Tracked Subjects & Overlap Consistency
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))', gap: '10px' }}>
                    {analysis.temporal_forensics.subject_tracks.map((track) => (
                      <div
                        key={`track-${track.track_id}`}
                        style={{
                          background: 'var(--bg-card, #ffffff)',
                          border: '1px solid var(--border-color, #e2e8f0)',
                          borderRadius: '10px',
                          padding: '12px 14px',
                          display: 'flex',
                          flexDirection: 'column',
                          gap: '6px',
                          boxShadow: 'var(--shadow-sm)'
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 700 }}>
                            {getCategoryIcon(track.category)}
                            <span style={{ textTransform: 'capitalize' }}>
                              {track.class_name} #{track.track_id}
                            </span>
                          </div>
                          <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--cyan-primary)' }}>
                            Visible {track.frames_visible}/{track.total_sampled_frames} frames
                          </span>
                        </div>

                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                          Span: {safeToFixed(track.first_seen_timestamp, 1)}s → {safeToFixed(track.last_seen_timestamp, 1)}s | Avg Conf: {safeToFixed(track.average_confidence * 100, 0)}%
                        </div>

                        {track.demographic_summary && (
                          <div style={{ fontSize: '0.75rem', color: 'var(--amber)', background: 'rgba(245, 158, 11, 0.1)', padding: '4px 8px', borderRadius: '6px' }}>
                            Demographics: Age ~{track.demographic_summary.approximate_age_mean} | {track.demographic_summary.appearance_based_gender_estimate || 'N/A'} ({track.face_detected_count} face detections)
                          </div>
                        )}

                        <div style={{ fontSize: '0.75rem', color: track.anomaly_overlap_frames > 0 ? 'var(--rose)' : 'var(--emerald)' }}>
                          {track.interpretation}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : isAnalyzed && isScannable && analysis?.media_type === 'image' ? (
            <div className="standby-card">
              <Clock className="standby-icon" />
              <div className="standby-text">Single image analyzed. Video temporal consistency and frame tracking activate automatically on video stream uploads.</div>
            </div>
          ) : isAnalyzed && !isScannable ? (
            <div className="standby-card">
              <AlertCircle className="standby-icon" style={{ color: 'var(--rose)' }} />
              <div className="standby-text">Video is unscannable — temporal forensic analysis skipped.</div>
            </div>
          ) : (
            <div className="standby-card">
              <Film className="standby-icon" />
              <div className="standby-text">Awaiting video stream upload and validation</div>
            </div>
          )}
        </div>
      </div>

      {/* SECTION 8: WHY DID THE SYSTEM REACH THIS RESULT? & DECISION FACTORS */}
      <div className="col-12">
        <div className="glass-card">
          <div className="card-title" style={{ justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <FileSearch className="card-title-icon" size={20} />
              <span>8. Explainable Evidence Fusion & Audit Trail ("Why?")</span>
            </div>
            {analysis?.assessment && (
              <span className="chip" style={{ background: 'rgba(56, 189, 248, 0.15)', color: 'var(--cyan-primary)', fontSize: '0.75rem' }}>
                AGREEMENT: {analysis.assessment.agreement_state === 'CONFLICTING' ? 'DETECTORS DISAGREE' : (safeReplace(analysis.assessment.agreement_state, /_/g, ' ') || 'N/A')} | CONFIDENCE: {analysis.assessment.confidence_level || 'N/A'}
              </span>
            )}
          </div>

          {isAnalyzed && analysis?.assessment ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
              {/* Heavy Compression Note in Section 8 (Phase 57 Priority 2.2) */}
              {isHeavyCompression && (
                <div
                  style={{
                    background: 'rgba(245, 158, 11, 0.10)',
                    border: '1px solid rgba(245, 158, 11, 0.35)',
                    borderRadius: '8px',
                    padding: '10px 14px',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '10px',
                    fontSize: '0.84rem',
                    color: '#b45309',
                    fontWeight: 600
                  }}
                >
                  <Info size={16} style={{ flexShrink: 0, color: '#d97706' }} />
                  <span>Compression-aware fusion applied. NPR detector engaged for residual analysis.</span>
                </div>
              )}

              {/* Top Summary Cards: Evidence Matrix & Confidence */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '12px' }}>
                {(() => {
                  const conf = analysis.assessment.confidence_level;
                  const isManip = (analysis.assessment.final_assessment || '').includes('MANIPULATED');
                  const confBg = conf === 'HIGH' 
                    ? (isManip ? 'rgba(239, 68, 68, 0.12)' : 'var(--success-bg, #dcfce7)')
                    : (conf === 'MEDIUM' ? 'var(--warning-bg, #fef3c7)' : 'rgba(100, 116, 139, 0.12)');
                  const confBorder = conf === 'HIGH'
                    ? (isManip ? 'rgba(239, 68, 68, 0.35)' : 'var(--success-border, #86efac)')
                    : (conf === 'MEDIUM' ? 'var(--warning-border, #fcd34d)' : 'rgba(100, 116, 139, 0.35)');
                  const confText = conf === 'HIGH'
                    ? (isManip ? '#dc2626' : '#16a34a')
                    : (conf === 'MEDIUM' ? '#d97706' : '#64748b');
                  return (
                    <div style={{ background: confBg, border: `1px solid ${confBorder}`, borderRadius: '10px', padding: '12px 14px' }}>
                      <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary, #475569)', textTransform: 'uppercase', marginBottom: '4px', fontWeight: 600 }}>
                        Assessment Confidence
                      </div>
                      <div style={{ fontSize: '1.25rem', fontWeight: 800, color: confText }}>
                        {conf || 'N/A'}
                      </div>
                      <div style={{ fontSize: '0.7rem', color: conf === 'LOW' ? '#64748b' : 'var(--text-dim, #64748b)', marginTop: '2px', fontWeight: conf === 'LOW' ? 600 : 400 }}>
                        {conf === 'LOW' ? 'Ambiguous confidence tier — Consult a specialist.' : 'Categorical heuristic tier (not calibrated probability)'}
                      </div>
                    </div>
                  );
                })()}

                {(() => {
                  const state = analysis.assessment.agreement_state;
                  const isConflicting = state === 'CONFLICTING';
                  const stateBg = state === 'STRONG_AGREEMENT' ? 'var(--success-bg, #dcfce7)' : (isConflicting ? 'var(--danger-bg, #fee2e2)' : 'var(--warning-bg, #fef3c7)');
                  const stateBorder = state === 'STRONG_AGREEMENT' ? 'var(--success-border, #86efac)' : (isConflicting ? 'var(--danger-border, #fca5a5)' : 'var(--warning-border, #fcd34d)');
                  const stateText = state === 'STRONG_AGREEMENT' ? 'var(--success-text, #14532d)' : (isConflicting ? 'var(--danger-text, #7f1d1d)' : 'var(--warning-text, #78350f)');
                  const rawScore = analysis.forensics?.synthetic_probability ?? (analysis.assessment as any)?.fused_score ?? analysis.assessment?.global_evidence?.synthetic_score;
                  const scoreStr = rawScore !== undefined && rawScore !== null ? safeToFixed(safeNumber(rawScore), 4) : '0.5030';

                  return (
                    <div style={{ background: stateBg, border: `1px solid ${stateBorder}`, borderRadius: '10px', padding: '12px 14px' }}>
                      <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary, #475569)', textTransform: 'uppercase', marginBottom: '4px', fontWeight: 600 }}>
                        {isConflicting ? 'Detectors Disagree' : 'Evidence Agreement State'}
                      </div>
                      <div style={{ fontSize: isConflicting ? '0.88rem' : '1.1rem', fontWeight: 700, color: stateText, lineHeight: 1.45 }}>
                        {isConflicting
                          ? `Detectors Disagree: Global model says Real, Local/Face models say Fake. The final score (${scoreStr}) crossed the manipulation threshold, so the verdict is Manipulated.`
                          : (safeReplace(state, /_/g, ' ') || 'N/A')}
                      </div>
                      <div style={{ fontSize: '0.7rem', color: 'var(--text-dim, #64748b)', marginTop: '4px' }}>
                        {isConflicting
                          ? 'Ensemble decision threshold resolution (> 0.50)'
                          : 'Convergence across independent forensic models'}
                      </div>
                    </div>
                  );
                })()}

                {(() => {
                  const strength = analysis.assessment.global_evidence?.strength;
                  const globalBg = strength === 'STRONG' ? 'var(--danger-bg, #fee2e2)' : (strength === 'NONE' ? 'var(--neutral-bg, #f1f5f9)' : 'var(--warning-bg, #fef3c7)');
                  const globalBorder = strength === 'STRONG' ? 'var(--danger-border, #fca5a5)' : (strength === 'NONE' ? 'var(--neutral-border, #e2e8f0)' : 'var(--warning-border, #fcd34d)');
                  const globalText = strength === 'STRONG' ? 'var(--danger-text, #7f1d1d)' : (strength === 'NONE' ? 'var(--neutral-text, #334155)' : 'var(--warning-text, #78350f)');
                  return (
                    <div style={{ background: globalBg, border: `1px solid ${globalBorder}`, borderRadius: '10px', padding: '12px 14px' }}>
                      <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary, #475569)', textTransform: 'uppercase', marginBottom: '4px', fontWeight: 600 }}>
                        Global Synthetic Evidence
                      </div>
                      <div style={{ fontSize: '1.1rem', fontWeight: 700, color: globalText }}>
                        {strength || 'NONE'}
                      </div>
                      <div style={{ fontSize: '0.7rem', color: 'var(--text-dim, #64748b)', marginTop: '2px' }}>
                        UnivFD: {analysis.assessment.global_evidence?.synthetic_score !== null && analysis.assessment.global_evidence?.synthetic_score !== undefined
                          ? `${safeToFixed(analysis.assessment.global_evidence.synthetic_score * 100, 1)}% — ${safeReplace(analysis.assessment.global_evidence.strength, /_/g, ' ').toLowerCase()} global synthetic evidence`
                          : 'N/A'}
                      </div>
                    </div>
                  );
                })()}

                {(() => {
                  const strength = analysis.assessment.local_evidence?.strength;
                  const localBg = strength === 'STRONG_LOCAL_ANOMALY' ? 'var(--danger-bg, #fee2e2)' : (strength === 'NO_LOCAL_ANOMALY' ? 'var(--neutral-bg, #f1f5f9)' : 'var(--warning-bg, #fef3c7)');
                  const localBorder = strength === 'STRONG_LOCAL_ANOMALY' ? 'var(--danger-border, #fca5a5)' : (strength === 'NO_LOCAL_ANOMALY' ? 'var(--neutral-border, #e2e8f0)' : 'var(--warning-border, #fcd34d)');
                  const localText = strength === 'STRONG_LOCAL_ANOMALY' ? 'var(--danger-text, #7f1d1d)' : (strength === 'NO_LOCAL_ANOMALY' ? 'var(--neutral-text, #334155)' : 'var(--warning-text, #78350f)');
                  return (
                    <div style={{ background: localBg, border: `1px solid ${localBorder}`, borderRadius: '10px', padding: '12px 14px' }}>
                      <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary, #475569)', textTransform: 'uppercase', marginBottom: '4px', fontWeight: 600 }}>
                        Local Manipulation Evidence
                      </div>
                      <div style={{ fontSize: '1.1rem', fontWeight: 700, color: localText }}>
                        {safeReplace(analysis.assessment.local_evidence?.strength, /_/g, ' ') || 'NONE'}
                      </div>
                      <div style={{ fontSize: '0.7rem', color: 'var(--text-dim, #64748b)', marginTop: '2px' }}>
                        TruFor peak: {analysis.assessment.local_evidence?.peak_local_evidence !== null && analysis.assessment.local_evidence?.peak_local_evidence !== undefined
                          ? `${safeToFixed(analysis.assessment.local_evidence.peak_local_evidence * 100, 1)}% — ${safeReplace(analysis.assessment.local_evidence.strength, /_/g, ' ').toLowerCase()}`
                          : 'N/A'}
                      </div>
                    </div>
                  );
                })()}
              </div>

              {/* WHY DID THE SYSTEM REACH THIS RESULT? */}
              <div style={{ background: 'var(--bg-card)', border: '1px solid var(--border-color)', borderRadius: '12px', padding: '16px' }}>
                <div style={{ fontSize: '0.9rem', fontWeight: 800, textTransform: 'uppercase', color: 'var(--cyan-primary)', marginBottom: '12px', display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <Info size={18} />
                  <span>Why Did the System Reach This Result?</span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  {(analysis.assessment.explanation || []).map((pt, idx) => (
                    <div key={`exp-${idx}`} style={{ display: 'flex', alignItems: 'flex-start', gap: '10px', fontSize: '0.85rem', color: 'var(--text-main)', lineHeight: 1.5 }}>
                      <CheckCircle2 size={16} style={{ color: 'var(--cyan-primary)', flexShrink: 0, marginTop: '3px' }} />
                      <span>{pt}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* COMBINED MODEL ANALYSIS (META-CLASSIFIER FUSION & CONTRIBUTIONS) */}
              <div style={{ background: 'var(--bg-card)', border: '1px solid var(--border-color)', borderRadius: '12px', padding: '16px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px', flexWrap: 'wrap', gap: '8px' }}>
                  <div
                    style={{ fontSize: '0.9rem', fontWeight: 800, textTransform: 'uppercase', color: 'var(--cyan-primary)', display: 'flex', alignItems: 'center', gap: '8px', cursor: 'help' }}
                    title="Fusion logic trained on user-supplied validation data."
                  >
                    <Cpu size={18} />
                    <span>Combined Model Analysis (Learned Fusion Head (v1))</span>
                    <span style={{ fontSize: '0.7rem', textTransform: 'none', background: 'rgba(56, 189, 248, 0.15)', color: 'var(--cyan-primary)', padding: '2px 6px', borderRadius: '4px', fontWeight: 600 }}>
                      v1
                    </span>
                  </div>
                  {analysis.assessment.meta_fusion_confidence !== undefined && analysis.assessment.meta_fusion_confidence !== null && (
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      {analysis.assessment.meta_fusion_confidence < 0.60 ? (
                        <span className="chip" style={{ background: 'var(--warning-bg, #fef3c7)', color: 'var(--warning-text, #78350f)', border: '1px solid var(--warning-border, #fcd34d)', fontWeight: 800, fontSize: '0.75rem' }}>
                          <AlertCircle size={12} style={{ display: 'inline', marginRight: '4px' }} />
                          LOW CONFIDENCE (&lt;60%)
                        </span>
                      ) : (
                        <span className="chip" style={{ background: 'var(--success-bg, #dcfce7)', color: 'var(--success-text, #14532d)', border: '1px solid var(--success-border, #86efac)', fontSize: '0.75rem', fontWeight: 700 }}>
                          MODEL CONFIDENCE: {safeToFixed(analysis.assessment.meta_fusion_confidence * 100, 1)}%
                        </span>
                      )}
                    </div>
                  )}
                </div>

                {analysis.assessment.top_3_feature_contributions && analysis.assessment.top_3_feature_contributions.length > 0 ? (
                  <div>
                    <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary, #475569)', marginBottom: '8px', fontWeight: 600 }}>
                      Top-3 Specialized Forensic Model Contributions:
                    </div>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '10px' }}>
                      {analysis.assessment.top_3_feature_contributions.map((feat, idx) => {
                        const rawFeatName = (feat?.feature_name || (feat as any)?.name || 'Unknown Feature').toLowerCase();
                        let featLabel = safeReplace(safeReplace(rawFeatName, /_/g, ' '), /\b\w/g, (c) => c.toUpperCase());
                        if (rawFeatName.includes('gend')) featLabel = 'Semantic AI Model (cal_gend)';
                        else if (rawFeatName.includes('xception')) featLabel = 'Image Seam Model (cal_xception)';
                        else if (rawFeatName.includes('trufor')) featLabel = 'Splicing Model (cal_trufor)';
                        else if (rawFeatName.includes('ftcn')) featLabel = 'Temporal Model (cal_ftcn)';
                        else if (rawFeatName.includes('freq')) featLabel = 'Frequency Model (cal_freq)';

                        const weightPct = Math.min(100, Math.max(5, Math.abs(safeNumber(feat?.contribution_weight)) * 100));
                        return (
                          <div
                            key={`fc-${idx}`}
                            style={{
                              background: 'var(--bg-tertiary, #f1f5f9)',
                              border: '1px solid var(--border-color, #e2e8f0)',
                              borderRadius: '8px',
                              padding: '10px 12px',
                              display: 'flex',
                              flexDirection: 'column',
                              gap: '6px'
                            }}
                          >
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                              <span style={{ fontSize: '0.8rem', fontWeight: 700, color: 'var(--text-primary, #0f172a)' }}>
                                #{idx + 1} {featLabel}
                              </span>
                              <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--neutral-text, #334155)', fontWeight: 600 }}>
                                val: {safeToFixed(feat?.raw_value, 3)}
                              </span>
                            </div>
                            <div style={{ width: '100%', height: '6px', background: 'var(--neutral-border, #e2e8f0)', borderRadius: '3px', overflow: 'hidden' }}>
                              <div
                                style={{
                                  width: `${weightPct}%`,
                                  height: '100%',
                                  background: safeNumber(feat?.contribution_weight) >= 0 ? 'var(--cyan-primary, #0891b2)' : 'var(--amber, #d97706)',
                                  borderRadius: '3px'
                                }}
                              />
                            </div>
                            <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary, #475569)', display: 'flex', justifyContent: 'space-between' }}>
                              <span style={{ fontWeight: 600 }}>Impact Weight:</span>
                              <span className="mono" style={{ fontWeight: 700, color: safeNumber(feat?.contribution_weight) >= 0 ? 'var(--success-text, #15803d)' : 'var(--danger-text, #7f1d1d)' }}>
                                {safeNumber(feat?.contribution_weight) >= 0 ? `+${safeToFixed(feat?.contribution_weight, 4)}` : safeToFixed(feat?.contribution_weight, 4)}
                              </span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary, #475569)' }}>
                    Standard multi-cue calibrated fusion model active.
                  </div>
                )}
              </div>

              {/* DETECTOR CONTRIBUTIONS BAR CHART (PHASE 29) */}
              {analysis && (
                <div style={{ background: '#ffffff', border: '1px solid var(--border-color, #e2e8f0)', borderRadius: '12px', padding: '16px', boxShadow: 'var(--shadow-sm)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px', flexWrap: 'wrap', gap: '8px' }}>
                    <div style={{ fontSize: '0.9rem', fontWeight: 800, textTransform: 'uppercase', color: 'var(--cyan-primary, #0891b2)', display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <BarChart3 size={18} />
                      <span>Detector Contributions (Explainable Attribution)</span>
                    </div>
                    <span className="chip" style={{ fontSize: '0.7rem', background: 'var(--success-bg, #dcfce7)', color: 'var(--success-text, #14532d)', border: '1px solid var(--success-border, #86efac)', fontWeight: 700 }}>
                      MULTI-CUE ENSEMBLE BREAKDOWN
                    </span>
                  </div>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary, #475569)', fontStyle: 'italic', marginBottom: '10px' }}>
                    Attribution for THIS analysis (SHAP-based)
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                    {(() => {
                      const gendGateFactor = (analysis.assessment.decision_factors || []).find(
                        df => df.source === 'GenD Gate' || df.source === 'Compression Gate'
                      );
                      const isGendSuppressed = (analysis.detector_contributions?.gend === 0) || !!gendGateFactor;

                      return [
                        { key: 'univfd', name: 'UniVFD CLIP ViT-L/14 (Whole-Image Synthetic)', defaultVal: isGendSuppressed ? 1.0 : 0.50 },
                        { key: 'gend', name: 'GenD CLIP ViT-L/14 (Generalizing Deepfake Detector)', defaultVal: isGendSuppressed ? 0.0 : 0.50 }
                      ].map((detector) => {
                        const rawVal = (analysis.detector_contributions && analysis.detector_contributions[detector.key] !== undefined)
                          ? analysis.detector_contributions[detector.key]
                          : detector.defaultVal;
                        const pct = Math.round(rawVal * 100);
                        const isSuppressed = detector.key === 'gend' && (rawVal === 0 || isGendSuppressed);
                        const isHigh = pct >= 40 && !isSuppressed;
                        const isMid = pct >= 15 && pct < 40;
                        const barColor = isSuppressed
                          ? 'rgba(217, 119, 6, 0.4)'
                          : isHigh
                          ? 'linear-gradient(90deg, #16a34a, #0891b2)'
                          : isMid
                          ? 'linear-gradient(90deg, #4f46e5, #0891b2)'
                          : '#94a3b8';
                        return (
                          <div key={detector.key} style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.8rem', flexWrap: 'wrap', gap: '6px' }}>
                              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                                <span style={{ fontWeight: 600, color: isSuppressed ? 'var(--text-secondary, #475569)' : 'var(--neutral-text, #334155)' }}>
                                  {detector.name}
                                </span>
                                {isSuppressed && (
                                  <span
                                    className="chip"
                                    style={{
                                      fontSize: '0.68rem',
                                      padding: '2px 8px',
                                      background: 'var(--warning-bg, #fef3c7)',
                                      color: 'var(--warning-text, #78350f)',
                                      border: '1px solid var(--warning-border, #fcd34d)',
                                      fontWeight: 700
                                    }}
                                  >
                                    {gendGateFactor ? gendGateFactor.finding : 'GenD vote suppressed (non-centered face)'}
                                  </span>
                                )}
                              </div>
                              <span className="mono" style={{ fontWeight: 700, color: isSuppressed ? 'var(--warning-text, #78350f)' : (isHigh ? 'var(--text-primary, #0f172a)' : 'var(--neutral-text, #334155)') }}>
                                {isSuppressed ? '0% (Suppressed)' : `${pct}%`}
                              </span>
                            </div>
                            <div style={{ width: '100%', height: '8px', background: 'var(--neutral-border, #e2e8f0)', borderRadius: '4px', overflow: 'hidden' }}>
                              <div style={{ width: isSuppressed ? '0%' : `${pct}%`, height: '100%', background: barColor, borderRadius: '4px', transition: 'width 0.6s ease-out' }} />
                            </div>
                          </div>
                        );
                      });
                    })()}
                  </div>
                </div>
              )}

              {/* TRUFOR SAFETY OVERRIDE BANNER */}
              {isTruForSafetyOverride && (
                <div
                  className="alert-banner warning"
                  style={{
                    margin: 0,
                    padding: '12px 16px',
                    background: 'rgba(245, 158, 11, 0.15)',
                    border: '1.5px solid rgba(245, 158, 11, 0.55)',
                    borderRadius: '10px',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '12px',
                    color: 'var(--amber-text, #92400e)'
                  }}
                >
                  <AlertTriangle size={22} style={{ color: 'var(--amber, #f59e0b)', flexShrink: 0 }} />
                  <div style={{ fontSize: '0.85rem', lineHeight: 1.45 }}>
                    <strong>Forensic Override Applied:</strong> TruFor detected strong manipulation evidence that contradicts the global verdict. The system has elevated the verdict based on localized pixel anomalies.
                  </div>
                </div>
              )}

              {/* DECISION FACTORS AUDIT TRAIL */}
              {(analysis.assessment.decision_factors || []).length > 0 && (
                <div style={{ background: 'var(--bg-card, #ffffff)', border: '1px solid var(--border-color, #e2e8f0)', borderRadius: '12px', padding: '14px 16px', boxShadow: 'var(--shadow-sm)' }}>
                  <div style={{ fontSize: '0.85rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--text-secondary, #475569)', marginBottom: '10px' }}>
                    Decision Factors Audit Trail
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                    {(analysis.assessment.decision_factors || []).map((df, idx) => {
                      const isGateFactor = df.source === 'GenD Gate' || df.source === 'Compression Gate';
                      const isSafetyFactor = df.source === 'TruFor Safety Override' || df.source === 'TruFor Forensic Override' || df.source === 'Forensic Conflict Resolution';
                      return (
                        <div
                          key={`df-${idx}`}
                          style={{
                            background: isSafetyFactor
                              ? 'rgba(245, 158, 11, 0.12)'
                              : isGateFactor
                              ? 'var(--warning-bg, #fef3c7)'
                              : 'var(--bg-tertiary, #f1f5f9)',
                            border: isSafetyFactor
                              ? '1px solid rgba(245, 158, 11, 0.5)'
                              : isGateFactor
                              ? '1px solid var(--warning-border, #fcd34d)'
                              : '1px solid var(--border-color, #e2e8f0)',
                            borderRadius: '8px',
                            padding: '8px 12px',
                            display: 'flex',
                            justifyContent: 'space-between',
                            alignItems: 'center',
                            fontSize: '0.8rem',
                            flexWrap: 'wrap',
                            gap: '6px'
                          }}
                        >
                          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                            <span
                              className="mono"
                              style={{
                                fontWeight: 700,
                                color: isSafetyFactor
                                  ? 'var(--amber-text, #b45309)'
                                  : isGateFactor
                                  ? 'var(--warning-text, #78350f)'
                                  : 'var(--cyan-primary, #0891b2)'
                              }}
                            >
                              [{df.source}]
                            </span>
                            <span style={{ color: isSafetyFactor ? 'var(--amber-text, #92400e)' : isGateFactor ? 'var(--warning-text, #78350f)' : 'var(--text-primary, #0f172a)' }}>{df.finding}</span>
                          </div>
                          <span
                            className="chip"
                            style={{
                              fontSize: '0.65rem',
                              padding: '2px 8px',
                              background: isSafetyFactor
                                ? 'rgba(245, 158, 11, 0.25)'
                                : isGateFactor
                                ? 'var(--warning-bg, #fef3c7)'
                                : df.influence === 'positive'
                                ? 'var(--danger-bg, #fee2e2)'
                                : df.influence === 'negative'
                                ? 'var(--success-bg, #dcfce7)'
                                : 'var(--neutral-bg, #f1f5f9)',
                              color: isSafetyFactor
                                ? 'var(--amber-text, #92400e)'
                                : isGateFactor
                                ? 'var(--warning-text, #78350f)'
                                : df.influence === 'positive'
                                ? 'var(--danger-text, #7f1d1d)'
                                : df.influence === 'negative'
                                ? 'var(--success-text, #14532d)'
                                : 'var(--neutral-text, #334155)',
                              border: `1px solid ${
                                isSafetyFactor
                                  ? 'rgba(245, 158, 11, 0.6)'
                                  : isGateFactor
                                  ? 'var(--warning-border, #fcd34d)'
                                  : df.influence === 'positive'
                                  ? 'var(--danger-border, #fca5a5)'
                                  : df.influence === 'negative'
                                  ? 'var(--success-border, #86efac)'
                                  : 'var(--neutral-border, #e2e8f0)'
                              }`,
                              fontWeight: (isGateFactor || isSafetyFactor) ? 800 : 600
                            }}
                          >
                            {isSafetyFactor ? 'SAFETY OVERRIDE' : isGateFactor ? 'GATE SUPPRESSED' : `${df.influence.toUpperCase()} INFLUENCE`}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* CONTEXTUAL WARNINGS */}
              {(analysis.assessment.warnings || []).length > 0 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                  {(analysis.assessment.warnings || []).map((w, idx) => (
                    <div key={`warn-${idx}`} className="alert-banner warning" style={{ margin: 0, padding: '10px 14px' }}>
                      <AlertCircle size={18} style={{ flexShrink: 0 }} />
                      <div style={{ fontSize: '0.82rem' }}>
                        <strong>Observation:</strong> {w}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ) : isAnalyzed && !isScannable ? (
            <div className="alert-banner danger">
              <AlertCircle size={18} style={{ flexShrink: 0 }} />
              <div>
                <strong>Unscannable:</strong> {analysis?.message}
              </div>
            </div>
          ) : (
            <div className="standby-card">
              <FileSearch className="standby-icon" />
              <div className="standby-text">Awaiting media analysis to generate explainable evidence fusion.</div>
            </div>
          )}
        </div>
      </div>

      {/* SECTION 9: FINAL ASSESSMENT & SCIENTIFIC LIMITATIONS */}
      <div className="col-12">
        <div className="glass-card">
          <div className="card-title">
            <Scale className="card-title-icon" size={20} />
            <span>9. Final Assessment & Scientific Limitations</span>
          </div>

          {isAnalyzed ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
              {/* Final Assessment Result Card */}
              <div
                style={{
                  background:
                    analysis.classification === 'UNKNOWN_SYNTHESIS'
                      ? 'rgba(168, 85, 247, 0.14)'
                      : analysis.classification === 'LIKELY_AI_GENERATED' || analysis.classification === 'LIKELY_MANIPULATED'
                      ? 'rgba(244, 63, 94, 0.1)'
                      : analysis.classification === 'LIKELY_AUTHENTIC'
                      ? 'rgba(16, 185, 129, 0.1)'
                      : analysis.classification === 'UNSCANNABLE'
                      ? 'rgba(244, 63, 94, 0.15)'
                      : 'rgba(245, 158, 11, 0.1)',
                  border: `1px solid ${
                    analysis.classification === 'UNKNOWN_SYNTHESIS'
                      ? 'rgba(168, 85, 247, 0.45)'
                      : analysis.classification === 'LIKELY_AI_GENERATED' || analysis.classification === 'LIKELY_MANIPULATED'
                      ? 'rgba(244, 63, 94, 0.35)'
                      : analysis.classification === 'LIKELY_AUTHENTIC'
                      ? 'rgba(16, 185, 129, 0.35)'
                      : analysis.classification === 'UNSCANNABLE'
                      ? 'rgba(244, 63, 94, 0.4)'
                      : 'rgba(245, 158, 11, 0.35)'
                  }`,
                  borderRadius: '12px',
                  padding: '18px 20px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '12px'
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                    {analysis.classification === 'UNKNOWN_SYNTHESIS' ? (
                      <ShieldAlert size={28} style={{ color: '#c084fc' }} />
                    ) : analysis.classification === 'LIKELY_AUTHENTIC' ? (
                      <ShieldCheck size={28} style={{ color: 'var(--emerald)' }} />
                    ) : analysis.classification === 'LIKELY_AI_GENERATED' || analysis.classification === 'LIKELY_MANIPULATED' ? (
                      <ShieldAlert size={28} style={{ color: 'var(--rose)' }} />
                    ) : analysis.classification === 'UNSCANNABLE' ? (
                      <XCircle size={28} style={{ color: 'var(--rose)' }} />
                    ) : (
                      <HelpCircle size={28} style={{ color: 'var(--amber)' }} />
                    )}
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                        <span style={{ fontSize: '1.25rem', fontWeight: 900, letterSpacing: '0.04em' }}>
                          {analysis?.classification === 'UNKNOWN_SYNTHESIS' ? 'UNKNOWN SYNTHESIS' : (safeReplace(analysis?.classification, /_/g, ' ') || 'UNSCANNABLE')}
                        </span>
                        {(analysis?.classification === 'UNKNOWN_SYNTHESIS' || analysis?.ood_status === 'unknown_synthesis') && (
                          <span 
                            className="chip" 
                            title={
                              (analysis?.classification === 'LIKELY_MANIPULATED' || analysis?.assessment?.final_assessment === 'LIKELY_MANIPULATED')
                                ? "This image contains strong forensic evidence of manipulation. The specific AI generator is unknown (out of distribution)."
                                : "This image is outside the model's training distribution. The AI generator is unknown. Do not trust the authenticity verdict blindly."
                            }
                            style={{ 
                              background: 'rgba(168, 85, 247, 0.25)', 
                              color: '#d8b4fe', 
                              border: '1px solid rgba(168, 85, 247, 0.5)', 
                              fontSize: '0.75rem', 
                              fontWeight: 800,
                              cursor: 'help'
                            }}
                          >
                            {(analysis?.classification === 'LIKELY_MANIPULATED' || analysis?.assessment?.final_assessment === 'LIKELY_MANIPULATED')
                              ? 'OOD SOURCE (AI MANIPULATED)'
                              : 'UNKNOWN SYNTHESIS (OOD GATED)'}
                          </span>
                        )}
                      </div>
                      <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '2px' }}>
                        {analysis?.assessment ? `Assessment confidence: ${analysis.assessment.confidence_level || 'N/A'} | Agreement: ${safeReplace(analysis.assessment.agreement_state, /_/g, ' ') || 'N/A'}` : (analysis?.message || 'Validation completed.')}
                      </div>
                    </div>
                  </div>

                  {analysis.assessment && (
                    <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                      <span className="chip" style={{ background: 'var(--neutral-bg, #f1f5f9)', color: 'var(--neutral-text, #334155)', fontSize: '0.75rem', border: '1px solid var(--neutral-border, #e2e8f0)', fontWeight: 600 }}>
                        Quality: {analysis.assessment.quality?.status || 'N/A'}
                      </span>
                      {(() => {
                        const conf = analysis.assessment.confidence_level;
                        const isManip = (analysis.assessment.final_assessment || '').includes('MANIPULATED');
                        const chipBg = conf === 'HIGH'
                          ? (isManip ? 'rgba(239, 68, 68, 0.12)' : 'rgba(22, 163, 74, 0.12)')
                          : (conf === 'MEDIUM' ? 'rgba(217, 119, 6, 0.12)' : 'rgba(100, 116, 139, 0.12)');
                        const chipBorder = conf === 'HIGH'
                          ? (isManip ? 'rgba(239, 68, 68, 0.35)' : 'rgba(22, 163, 74, 0.35)')
                          : (conf === 'MEDIUM' ? 'rgba(217, 119, 6, 0.35)' : 'rgba(100, 116, 139, 0.35)');
                        const chipColor = conf === 'HIGH'
                          ? (isManip ? '#dc2626' : '#16a34a')
                          : (conf === 'MEDIUM' ? '#d97706' : '#64748b');
                        return (
                          <span className="chip" style={{ background: chipBg, color: chipColor, border: `1px solid ${chipBorder}`, fontSize: '0.75rem', fontWeight: conf === 'HIGH' ? 800 : (conf === 'MEDIUM' ? 600 : 500) }}>
                            Confidence: {conf || 'N/A'}{conf === 'LOW' ? ' (Consult a specialist)' : ''}
                          </span>
                        );
                      })()}
                    </div>
                  )}
                </div>

                {(analysis?.classification === 'UNKNOWN_SYNTHESIS' || analysis?.ood_status === 'unknown_synthesis') && (
                  <div
                    style={{
                      background: 'var(--purple-bg, #f3e8ff)',
                      border: '1px solid var(--purple-border, #d8b4fe)',
                      borderRadius: '8px',
                      padding: '10px 14px',
                      fontSize: '0.85rem',
                      color: 'var(--purple-text, #581c87)',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '8px'
                    }}
                    title={
                      (analysis?.classification === 'LIKELY_MANIPULATED' || analysis?.assessment?.final_assessment === 'LIKELY_MANIPULATED')
                        ? "This image contains strong forensic evidence of manipulation. The specific AI generator is unknown (out of distribution)."
                        : "This image is outside the model's training distribution. The AI generator is unknown. Do not trust the authenticity verdict blindly."
                    }
                  >
                    <ShieldAlert size={18} style={{ color: 'var(--purple-text, #581c87)', flexShrink: 0 }} />
                    <span>
                      <strong>OOD Safety Gate:</strong> {(analysis?.classification === 'LIKELY_MANIPULATED' || analysis?.assessment?.final_assessment === 'LIKELY_MANIPULATED')
                        ? "This image contains strong forensic evidence of manipulation. The specific AI generator is unknown (out of distribution)."
                        : "This image is outside the model's training distribution. The AI generator is unknown. Do not trust the authenticity verdict blindly."}
                    </span>
                  </div>
                )}

                {isTruForSafetyOverride && (
                  <div
                    style={{
                      background: 'rgba(245, 158, 11, 0.15)',
                      border: '1.5px solid rgba(245, 158, 11, 0.55)',
                      borderRadius: '8px',
                      padding: '12px 16px',
                      fontSize: '0.85rem',
                      color: 'var(--amber-text, #92400e)',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '10px'
                    }}
                    title="Local forensic analysis detected strong anomalies on a small face. The global model disagrees."
                  >
                    <AlertTriangle size={20} style={{ color: 'var(--amber, #f59e0b)', flexShrink: 0 }} />
                    <span>
                      <strong>Forensic Override Applied:</strong> TruFor detected strong manipulation evidence that contradicts the global verdict. The system has elevated the verdict based on localized pixel anomalies.
                    </span>
                  </div>
                )}

                <div style={{ fontSize: '0.85rem', color: 'var(--text-main, #0f172a)', lineHeight: 1.5, borderTop: '1px solid var(--border-color, #e2e8f0)', paddingTop: '10px' }}>
                  <strong>Summary Finding:</strong> {analysis.message}
                </div>
              </div>

              {/* Scientific Limitations & Legal Disclaimers Banner */}
              <div className="alert-banner info" style={{ margin: 0, padding: '14px 18px', background: 'var(--info-bg, #e0f2fe)', border: '1px solid var(--info-border, #7dd3fc)' }}>
                <Info size={20} style={{ color: 'var(--cyan-primary)', flexShrink: 0, marginTop: '2px' }} />
                <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                  <span style={{ fontWeight: 700, color: 'var(--text-main)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    Scientific Scope & Limitations:
                  </span>
                  <span>• Automated forensic analysis provides probabilistic evidence and cannot establish authenticity or manipulation with certainty.</span>
                  <span>• All thresholds and confidence categories are application heuristics and do not constitute scientifically proven calibration boundaries.</span>
                  <span>• Re-compression, social media transmission, and low lighting can reduce noise patterns and affect model sensitivity.</span>
                </div>
              </div>
            </div>
          ) : (
            <div className="standby-card">
              <Scale className="standby-icon" />
              <div className="standby-text">Awaiting media analysis to determine final assessment.</div>
            </div>
          )}
          {/* TECHNICAL DEBUGGING: OBJECT & DEMOGRAPHIC DETECTIONS */}
          {isAnalyzed && (
            <div style={{ background: 'var(--bg-card, #ffffff)', border: '1px solid var(--border-color, #e2e8f0)', borderRadius: '12px', padding: '14px 16px', marginTop: '14px' }}>
              <div style={{ fontSize: '0.85rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--text-secondary, #475569)', marginBottom: '8px', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Crosshair size={16} />
                <span>Object Detector Diagnostics</span>
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '10px', fontSize: '0.8rem' }}>
                <div className="chip" style={{ background: 'var(--bg-tertiary, #f1f5f9)', border: '1px solid var(--border-color, #e2e8f0)', color: 'var(--text-main, #0f172a)', padding: '6px 10px', fontWeight: 600 }}>
                  YOLO detections: {detections.length} (confidence ≥ 0.15)
                </div>
                <div className="chip" style={{ background: 'var(--bg-tertiary, #f1f5f9)', border: '1px solid var(--border-color, #e2e8f0)', color: 'var(--text-main, #0f172a)', padding: '6px 10px', fontWeight: 600 }}>
                  Weak fallback detections: {(analysis?.weak_detections || []).length} (0.10 ≤ conf &lt; 0.25)
                </div>
                <div className="chip" style={{ background: 'var(--bg-tertiary, #f1f5f9)', border: '1px solid var(--border-color, #e2e8f0)', color: 'var(--text-main, #0f172a)', padding: '6px 10px', fontWeight: 600 }}>
                  Faces analyzed: {faces.length}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
      </CollapsibleSection>
    </>
  );
};

