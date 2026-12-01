import { useState } from 'react';
import { CheckCircle2, XCircle, ShieldAlert, Cpu, HelpCircle, ChevronDown, ChevronUp } from 'lucide-react';
import { AnalysisResponse } from '../types/analysis';
import { safeReplace } from '../utils/safeString';
import { safeNumber } from '../utils/safeNumber';
import { ConfidenceMeter } from './ConfidenceMeter';

const REASON_GUIDANCE: Record<string, { label: string; explanation: string; tip: string }> = {
  REASON_TOO_SMALL: {
    label: 'REASON_TOO_SMALL',
    explanation: 'Image is under 128 pixels on one side.',
    tip: 'Forensic neural networks require at least 128×128px to extract spatial and noise residuals. Please upload the original or a higher-resolution image.',
  },
  REASON_BLURRY: {
    label: 'REASON_BLURRY',
    explanation: 'Image is too blurry for forensic analysis.',
    tip: 'Heavy blur eliminates high-frequency noise patterns and edge artifacts needed for manipulation detection. Try uploading a sharp, in-focus image.',
  },
  REASON_TOO_DARK: {
    label: 'REASON_TOO_DARK',
    explanation: 'Image has insufficient contrast (too dark).',
    tip: 'Underexposed or near-black frames lack pixel variance for forensic validation. Upload media with adequate ambient lighting.',
  },
  REASON_TOO_BRIGHT: {
    label: 'REASON_TOO_BRIGHT',
    explanation: 'Image has insufficient contrast (too bright).',
    tip: 'Overexposed or blown-out white areas wash away camera sensor noise. Upload media with balanced exposure.',
  },
  REASON_NO_FACE: {
    label: 'REASON_NO_FACE',
    explanation: 'No face detected.',
    tip: 'Facial manipulation detectors require a clearly visible face. Ensure faces are unobscured and directly facing the camera.',
  },
  REASON_CORRUPT: {
    label: 'REASON_CORRUPT',
    explanation: 'File could not be decoded.',
    tip: 'The image header or stream could not be read. Verify that the file is not corrupted and is saved in JPEG, PNG, or WebP format.',
  },
  REASON_LOW_VARIANCE: {
    label: 'REASON_LOW_VARIANCE',
    explanation: 'Image contains insufficient visual information.',
    tip: 'Solid or uniform pixel fields lack textural entropy for analysis. Upload an image containing rich visual details.',
  },
};

interface ValidationCardProps {
  analysis: AnalysisResponse | null;
}

export const ValidationCard: React.FC<ValidationCardProps> = ({ analysis }) => {
  const [showLearnMore, setShowLearnMore] = useState(false);

  if (!analysis) {
    return (
      <div className="glass-card">
        <div className="card-title">
          <CheckCircle2 className="card-title-icon" size={20} />
          <span>3. Validation & Quality Inspection</span>
        </div>
        <div className="standby-card">
          <Cpu className="standby-icon" />
          <div className="standby-text">Upload media and click Analyze to trigger validation.</div>
        </div>
      </div>
    );
  }

  const scannable = analysis.scannable ?? false;
  const isLocOverride =
    analysis.localization_override_applied ??
    analysis.assessment?.localization_override_applied ??
    false;

  const locDetails =
    analysis.localization_override_details ||
    analysis.assessment?.localization_override_details ||
    'Manipulation localized on detected face/subject.';

  const finalClassification = isLocOverride
    ? 'LIKELY_MANIPULATED'
    : (analysis.assessment?.final_assessment || analysis.classification || (scannable ? 'LIKELY_AUTHENTIC' : 'UNSCANNABLE'));

  const message = isLocOverride
    ? `${locDetails} Global synthetic probability is low, but localized forensic analysis detected critical anomalies.`
    : (analysis.message || (scannable ? 'Media is valid and ready for forensic analysis.' : 'Media rejected as unscannable.'));

  const metadata = analysis.metadata || ({} as any);
  const qm = metadata?.quality_metrics;
  const processing_time_ms = analysis.processing_time_ms;

  const reasonCode =
    analysis.unscannable_reason_code ||
    qm?.unscannable_reason_code ||
    (!scannable && message?.includes('128') ? 'REASON_TOO_SMALL' :
     !scannable && message?.toLowerCase().includes('blur') ? 'REASON_BLURRY' :
     !scannable && (message?.toLowerCase().includes('black') || message?.toLowerCase().includes('dark')) ? 'REASON_TOO_DARK' :
     !scannable && (message?.toLowerCase().includes('white') || message?.toLowerCase().includes('bright')) ? 'REASON_TOO_BRIGHT' :
     !scannable && (message?.toLowerCase().includes('decoded') || message?.toLowerCase().includes('corrupt')) ? 'REASON_CORRUPT' :
     undefined);

  const guidance = reasonCode ? REASON_GUIDANCE[reasonCode] : null;

  const formattedClassification = safeReplace(finalClassification, /_/g, ' ') || 'UNKNOWN';

  const isManipulated = finalClassification === 'LIKELY_MANIPULATED' || finalClassification === 'LIKELY_AI_GENERATED';
  const isOOD = finalClassification === 'UNKNOWN_SYNTHESIS';

  const syntheticScore = isLocOverride
    ? 0.85
    : safeNumber(
        analysis.forensics?.synthetic_probability ?? analysis.assessment?.global_evidence?.synthetic_score ?? (finalClassification === 'LIKELY_AUTHENTIC' ? 0.15 : 0.75),
        0.5
      );

  const bannerClass = !scannable
    ? 'danger'
    : isLocOverride || isManipulated
    ? 'danger'
    : isOOD
    ? 'warning'
    : 'info';

  return (
    <div className="glass-card">
      <div className="card-title" style={{ justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <CheckCircle2 className="card-title-icon" size={20} />
          <span>3. Validation & Quality Inspection</span>
        </div>
        <div>
          {scannable ? (
            <span className="chip chip-scannable">
              <CheckCircle2 size={14} /> SCANNABLE
            </span>
          ) : (
            <span className="chip chip-unscannable">
              <XCircle size={14} /> UNSCANNABLE
            </span>
          )}
        </div>
      </div>

      {/* Heavy Compression Amber Warning Banner (Phase 57 Priority 2.1) */}
      {(() => {
        const isHeavyCompression =
          qm?.compression_tier === 'HEAVY' ||
          analysis.assessment?.quality?.compression_tier === 'HEAVY' ||
          (qm?.estimated_jpeg_quality !== undefined && qm?.estimated_jpeg_quality !== null && qm?.estimated_jpeg_quality < 80) ||
          (analysis.assessment?.quality?.estimated_jpeg_quality !== undefined && analysis.assessment?.quality?.estimated_jpeg_quality !== null && analysis.assessment?.quality?.estimated_jpeg_quality < 80);
        const estimatedQ = qm?.estimated_jpeg_quality ?? analysis.assessment?.quality?.estimated_jpeg_quality;

        if (!isHeavyCompression) return null;

        return (
          <div
            style={{
              background: 'var(--amber-bg, rgba(245, 158, 11, 0.12))',
              border: '1.5px solid var(--amber-border, rgba(245, 158, 11, 0.55))',
              borderRadius: '10px',
              padding: '12px 16px',
              marginBottom: '16px',
              display: 'flex',
              alignItems: 'flex-start',
              gap: '12px',
              color: 'var(--amber-text, #b45309)'
            }}
          >
            <ShieldAlert size={20} style={{ flexShrink: 0, marginTop: '2px', color: '#d97706' }} />
            <div>
              <div style={{ fontWeight: 800, fontSize: '0.88rem', marginBottom: '3px' }}>
                Heavy Compression Warning
              </div>
              <div style={{ fontSize: '0.82rem', lineHeight: 1.45 }}>
                This image has been heavily compressed. Detection accuracy is reduced. For accurate analysis, upload the original file.
              </div>
              <div style={{ fontSize: '0.78rem', marginTop: '4px', fontWeight: 700 }}>
                {estimatedQ !== undefined && estimatedQ !== null ? `Estimated quality: Q${estimatedQ}` : 'Estimated quality: Q < 80'}
              </div>
            </div>
          </div>
        );
      })()}

      <div className={`alert-banner ${bannerClass}`}>
        {!scannable || isLocOverride || isManipulated ? (
          <ShieldAlert size={20} style={{ flexShrink: 0, color: 'var(--rose)' }} />
        ) : isOOD ? (
          <ShieldAlert size={20} style={{ flexShrink: 0, color: 'var(--amber)' }} />
        ) : (
          <CheckCircle2 size={20} style={{ flexShrink: 0 }} />
        )}
        <div style={{ width: '100%' }}>
          <div style={{ fontWeight: 700, marginBottom: '2px', display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
            <span>{scannable ? `Status: ${formattedClassification}` : 'Media Rejected as Unscannable'}</span>
            {!scannable && reasonCode && (
              <span
                className="chip"
                title={guidance?.explanation || reasonCode}
                style={{
                  background: 'rgba(239, 68, 68, 0.14)',
                  color: 'var(--rose)',
                  border: '1px solid rgba(239, 68, 68, 0.35)',
                  fontSize: '0.72rem',
                  fontWeight: 800,
                  letterSpacing: '0.04em'
                }}
              >
                {reasonCode}
              </span>
            )}
            {isLocOverride && (
              <span
                className="chip"
                style={{
                  background: 'rgba(220, 38, 38, 0.12)',
                  color: 'var(--rose)',
                  border: '1px solid rgba(220, 38, 38, 0.35)',
                  fontSize: '0.7rem',
                  fontWeight: 800
                }}
              >
                LOCALIZATION OVERRIDE
              </span>
            )}
            {isOOD && (
              <span 
                className="chip" 
                title="This image is outside the model's training distribution. The AI generator is unknown. Do not trust the authenticity verdict blindly."
                style={{ 
                  background: 'rgba(217, 119, 6, 0.12)', 
                  color: 'var(--amber)', 
                  border: '1px solid rgba(217, 119, 6, 0.35)', 
                  fontSize: '0.7rem',
                  cursor: 'help'
                }}
              >
                OOD GATED
              </span>
            )}
            {analysis.assessment?.decision_factors?.find(df => df.source === 'GenD Gate' || df.source === 'Compression Gate') && (
              <span
                className="chip"
                style={{
                  background: 'rgba(217, 119, 6, 0.12)',
                  color: 'var(--amber)',
                  border: '1px solid rgba(217, 119, 6, 0.35)',
                  fontSize: '0.7rem',
                  fontWeight: 800
                }}
              >
                {analysis.assessment.decision_factors.find(df => df.source === 'GenD Gate' || df.source === 'Compression Gate')?.finding}
              </span>
            )}
          </div>
          <div>{message}</div>

          {!scannable && guidance && (
            <div style={{ marginTop: '8px' }}>
              <button
                type="button"
                onClick={() => setShowLearnMore(!showLearnMore)}
                style={{
                  background: 'transparent',
                  border: 'none',
                  color: 'var(--cyan-primary, #0284c7)',
                  cursor: 'pointer',
                  padding: 0,
                  fontSize: '0.8rem',
                  fontWeight: 600,
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '4px'
                }}
              >
                <HelpCircle size={13} />
                <span>{showLearnMore ? 'Hide explanation' : 'Learn more about this rejection'}</span>
                {showLearnMore ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
              </button>
              {showLearnMore && (
                <div
                  style={{
                    marginTop: '8px',
                    padding: '10px 12px',
                    borderRadius: '8px',
                    background: 'rgba(0, 0, 0, 0.04)',
                    border: '1px solid rgba(0, 0, 0, 0.08)',
                    fontSize: '0.82rem',
                    lineHeight: 1.45
                  }}
                >
                  <div style={{ fontWeight: 600, color: 'var(--text-primary, #0f172a)', marginBottom: '4px' }}>
                    {guidance.explanation}
                  </div>
                  <div style={{ color: 'var(--text-secondary, #475569)' }}>
                    💡 <strong>Recommendation:</strong> {guidance.tip}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {scannable && (
        <div style={{ margin: '14px 0' }}>
          <ConfidenceMeter
            score={syntheticScore}
            label={isLocOverride ? "Overall manipulation probability (localization-backed)" : "Overall AI-generated probability"}
          />
        </div>
      )}

      <div className="metrics-grid">
        <div className="metric-item">
          <span className="metric-label">Status</span>
          <span className="metric-value mono" style={{ color: scannable ? 'var(--emerald)' : 'var(--rose)' }}>
            {scannable ? 'VALID' : 'UNSCANNABLE'}
          </span>
        </div>

        <div className="metric-item">
          <span className="metric-label">Dimensions</span>
          <span className="metric-value mono">
            {metadata?.width && metadata?.height ? `${metadata.width} × ${metadata.height} px` : 'N/A'}
          </span>
        </div>

        {analysis.media_type === 'image' ? (
          <>
            <div className="metric-item">
              <span className="metric-label">Channels</span>
              <span className="metric-value mono">{metadata?.channels || 3}</span>
            </div>

            <div className="metric-item">
              <span className="metric-label">Blur Score (Laplacian)</span>
              <span className="metric-value mono">{qm?.blur_score ?? 'N/A'}</span>
            </div>

            <div className="metric-item">
              <span className="metric-label">Avg Brightness</span>
              <span className="metric-value mono">{qm?.brightness !== undefined ? `${qm.brightness} / 255` : 'N/A'}</span>
            </div>

            <div className="metric-item">
              <span className="metric-label">Variance</span>
              <span className="metric-value mono">{qm?.variance ?? 'N/A'}</span>
            </div>
          </>
        ) : (
          <>
            <div className="metric-item">
              <span className="metric-label">Frame Rate (FPS)</span>
              <span className="metric-value mono">{metadata?.fps ?? 'N/A'}</span>
            </div>

            <div className="metric-item">
              <span className="metric-label">Duration</span>
              <span className="metric-value mono">{metadata?.duration_seconds ? `${metadata.duration_seconds}s` : 'N/A'}</span>
            </div>

            <div className="metric-item">
              <span className="metric-label">Frame Count</span>
              <span className="metric-value mono">{metadata?.frame_count ?? 'N/A'}</span>
            </div>

            <div className="metric-item">
              <span className="metric-label">Codec</span>
              <span className="metric-value mono">{metadata?.codec || 'Auto'}</span>
            </div>
          </>
        )}

        {qm?.compression_tier && (
          <div className="metric-item">
            <span className="metric-label">Compression Quality Tier</span>
            <span className="metric-value mono" style={{ color: qm.compression_tier === 'PRISTINE' ? 'var(--emerald)' : qm.compression_tier === 'MILD' ? 'var(--amber)' : 'var(--cyan-primary)' }}>
              {qm.compression_tier} {qm.estimated_jpeg_quality ? `(Est. Q${qm.estimated_jpeg_quality})` : ''}
            </span>
          </div>
        )}

        <div className="metric-item">
          <span className="metric-label">Processing Time</span>
          <span className="metric-value mono">{processing_time_ms ? `${processing_time_ms} ms` : 'N/A'}</span>
        </div>
      </div>
    </div>
  );
};
