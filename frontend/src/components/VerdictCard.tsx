import React from 'react';
import {
  ShieldCheck,
  CheckCircle2,
  HelpCircle,
  AlertTriangle,
  ShieldAlert,
  Info,
  Sparkles,
} from 'lucide-react';
import type { AnalysisResponse } from '../types/analysis.ts';
import { mapVerdict, VerdictDetails } from '../utils/verdictMapper.ts';

interface VerdictCardProps {
  analysis: AnalysisResponse | null | undefined;
}

export const VerdictCard: React.FC<VerdictCardProps> = ({ analysis }) => {
  if (!analysis) return null;

  const verdict: VerdictDetails = mapVerdict(analysis);

  const isGlobalAuthenticVeto = Boolean(
    analysis.global_authentic_veto_applied ||
    analysis.assessment?.global_authentic_veto_applied ||
    (analysis as any)?.assessment_report?.global_authentic_veto_applied
  );

  // Priority 1: Prevent any UI contradiction
  const isLocOverride = !isGlobalAuthenticVeto && Boolean(
    analysis.localization_override_applied ||
    analysis.assessment?.localization_override_applied ||
    verdict.localization_override_applied ||
    (analysis.manipulated_objects && analysis.manipulated_objects.some((obj: any) => (obj.manipulation_coverage ?? 0) > 0.70 || ((obj.attributes as any)?.max_coverage ?? 0) > 0.70)) ||
    ((analysis.assessment as any)?.manipulated_objects && (analysis.assessment as any).manipulated_objects.some((obj: any) => (obj.manipulation_coverage ?? 0) > 0.70 || ((obj.attributes as any)?.max_coverage ?? 0) > 0.70))
  );

  const isOodGated = Boolean(
    verdict.is_ood_gated ||
    analysis.ood_status === 'unknown_synthesis' ||
    analysis.assessment?.ood_status === 'unknown_synthesis' ||
    analysis.ood_override_applied ||
    analysis.assessment?.ood_override_applied ||
    analysis.classification === 'UNKNOWN_SYNTHESIS' ||
    analysis.assessment?.final_assessment === 'UNKNOWN_SYNTHESIS'
  );

  let displayHeadline = verdict.headline;
  let displayColor = verdict.color;
  let displayBgColor = verdict.bgColor;
  let displayBorderColor = verdict.borderColor;
  let displayIcon = verdict.icon;
  let displayConfidence = verdict.confidence_label;

  if (isLocOverride) {
    displayHeadline = 'Likely Manipulated';
    displayColor = '#f43f5e';
    displayBgColor = 'rgba(244, 63, 94, 0.14)';
    displayBorderColor = 'rgba(244, 63, 94, 0.45)';
    displayIcon = 'shield-alert';
    displayConfidence = analysis.assessment?.confidence_level === 'MEDIUM' ? 'Medium' : 'High';
  } else if (isOodGated && (displayHeadline.toLowerCase().includes('authentic') || verdict.tier.includes('AUTHENTIC'))) {
    displayHeadline = 'Unknown Generative Model';
    displayColor = '#c084fc';
    displayBgColor = 'rgba(192, 132, 252, 0.15)';
    displayBorderColor = 'rgba(192, 132, 252, 0.5)';
    displayIcon = 'purple-shield';
    displayConfidence = 'Low';
  }

  const renderIcon = () => {
    const iconSize = 72;
    switch (displayIcon) {
      case 'shield-check':
        return <ShieldCheck size={iconSize} style={{ color: displayColor }} />;
      case 'check-circle':
        return <CheckCircle2 size={iconSize} style={{ color: displayColor }} />;
      case 'help-circle':
        return <HelpCircle size={iconSize} style={{ color: displayColor }} />;
      case 'alert-triangle':
        return <AlertTriangle size={iconSize} style={{ color: displayColor }} />;
      case 'shield-alert':
        return <ShieldAlert size={iconSize} style={{ color: displayColor }} />;
      case 'purple-shield':
        return <ShieldAlert size={iconSize} style={{ color: '#c084fc' }} />;
      default:
        return <HelpCircle size={iconSize} style={{ color: displayColor }} />;
    }
  };

  const getConfidenceBadgeStyle = () => {
    const isAuthentic = !isLocOverride && !isOodGated && verdict.tier.includes('AUTHENTIC');
    switch (displayConfidence) {
      case 'High':
        return {
          background: isAuthentic ? 'rgba(22, 163, 74, 0.15)' : 'rgba(220, 38, 38, 0.15)',
          color: isAuthentic ? '#16a34a' : '#dc2626',
          border: isAuthentic ? '1.5px solid rgba(22, 163, 74, 0.5)' : '1.5px solid rgba(220, 38, 38, 0.5)',
          fontWeight: 800,
        };
      case 'Medium':
        return {
          background: isAuthentic ? 'rgba(217, 119, 6, 0.12)' : 'rgba(220, 38, 38, 0.12)',
          color: isAuthentic ? '#d97706' : '#dc2626',
          border: isAuthentic ? '1px solid rgba(217, 119, 6, 0.35)' : '1px solid rgba(220, 38, 38, 0.35)',
          fontWeight: 600,
        };
      case 'Low':
      default:
        return {
          background: 'rgba(100, 116, 139, 0.12)',
          color: '#64748b',
          border: '1px solid rgba(100, 116, 139, 0.35)',
          fontWeight: 600,
        };
    }
  };

  return (
    <div
      className="col-12"
      id="verdict-summary-card"
      style={{
        background: `linear-gradient(135deg, ${displayBgColor} 0%, var(--bg-card, #ffffff) 100%)`,
        border: `1.5px solid ${displayBorderColor}`,
        borderRadius: '16px',
        padding: '24px 28px',
        boxShadow: `var(--shadow-md, 0 4px 16px rgba(15, 23, 42, 0.08)), inset 0 0 24px 0 ${displayBgColor}`,
        backdropFilter: 'blur(12px)',
        marginBottom: '20px',
        transition: 'all 0.3s ease',
      }}
    >
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '24px',
        }}
      >
        {/* Left Section: Large Icon + Headlines */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '24px', flex: '1 1 500px' }}>
          <div
            style={{
              padding: '16px',
              borderRadius: '20px',
              background: 'var(--bg-tertiary, #f1f5f9)',
              border: `1px solid ${displayBorderColor}`,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              flexShrink: 0,
            }}
          >
            {renderIcon()}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
              <span
                style={{
                  fontSize: '28px',
                  fontWeight: 800,
                  letterSpacing: '-0.02em',
                  color: 'var(--text-main, #0f172a)',
                }}
              >
                {displayHeadline}
              </span>

              {/* Confidence Pill */}
              <span
                className="chip"
                style={{
                  ...getConfidenceBadgeStyle(),
                  fontSize: '0.8rem',
                  fontWeight: 700,
                  padding: '4px 10px',
                  borderRadius: '12px',
                  textTransform: 'uppercase',
                  letterSpacing: '0.05em',
                }}
              >
                {displayConfidence} Confidence
              </span>

              {(isOodGated && !isLocOverride && !verdict.tier.includes('AUTHENTIC') && !verdict.tier.includes('MANIPULATED')) && (
                <span
                  className="chip"
                  style={{
                    background: 'rgba(124, 58, 237, 0.12)',
                    color: '#6d28d9',
                    border: '1px solid rgba(124, 58, 237, 0.35)',
                    fontSize: '0.75rem',
                    fontWeight: 800,
                  }}
                >
                  <Sparkles size={12} style={{ marginRight: '4px' }} /> OOD SAFETY GATED
                </span>
              )}

              {isGlobalAuthenticVeto && (
                <span
                  className="chip"
                  style={{
                    background: 'rgba(16, 185, 129, 0.12)',
                    color: '#059669',
                    border: '1px solid rgba(16, 185, 129, 0.35)',
                    fontSize: '0.75rem',
                    fontWeight: 800,
                  }}
                >
                  <ShieldCheck size={12} style={{ marginRight: '4px' }} /> GLOBAL AUTHENTIC VETO
                </span>
              )}

              {isLocOverride && (
                <span
                  className="chip"
                  style={{
                    background: 'rgba(220, 38, 38, 0.12)',
                    color: '#b91c1c',
                    border: '1px solid rgba(220, 38, 38, 0.35)',
                    fontSize: '0.75rem',
                    fontWeight: 800,
                  }}
                >
                  <ShieldAlert size={12} style={{ marginRight: '4px' }} /> MANIPULATION LOCALIZED
                </span>
              )}
            </div>

            <p
              style={{
                fontSize: '16px',
                color: 'var(--text-muted, #475569)',
                margin: 0,
                lineHeight: 1.4,
                maxWidth: '680px',
              }}
            >
              {verdict.subtitle}
            </p>

            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
                marginTop: '4px',
                fontSize: '14.5px',
                color: 'var(--text-main, #0f172a)',
              }}
            >
              <span style={{ fontStyle: 'italic', color: 'var(--text-muted, #475569)' }}>
                Recommended action:{' '}
                <strong style={{ color: verdict.confidence_label === 'Low' ? '#64748b' : verdict.color, fontWeight: 700 }}>
                  {verdict.confidence_label === 'Low' ? 'Consult a specialist.' : verdict.user_action}
                </strong>
              </span>
            </div>
          </div>
        </div>

        {/* Right Section: Plain Language Tooltip Box */}
        <div
          style={{
            background: 'var(--bg-tertiary, #f1f5f9)',
            border: '1px solid var(--border-color, #e2e8f0)',
            borderRadius: '12px',
            padding: '14px 18px',
            flex: '0 1 340px',
            display: 'flex',
            flexDirection: 'column',
            gap: '6px',
          }}
        >
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              color: 'var(--cyan-primary)',
              fontSize: '0.85rem',
              fontWeight: 700,
            }}
          >
            <Info size={16} />
            <span>What does this mean?</span>
          </div>
          <div style={{ fontSize: '0.85rem', color: 'var(--text-muted, #475569)', lineHeight: 1.45 }}>
            {verdict.tooltip}
          </div>
        </div>
      </div>
    </div>
  );
};
