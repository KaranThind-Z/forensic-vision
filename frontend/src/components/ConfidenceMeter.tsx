import React from 'react';
import { safeNumber, safeToFixed } from '../utils/safeNumber.ts';

interface ConfidenceMeterProps {
  score: number; // Value from 0.0 to 1.0 representing AI-generated / manipulation probability
  label?: string;
  showDetails?: boolean;
}

export const ConfidenceMeter: React.FC<ConfidenceMeterProps> = ({
  score,
  label = 'Likelihood of manipulation',
  showDetails = true,
}) => {
  const safeScore = safeNumber(score, 0.5);
  const percent = Math.max(0, Math.min(100, safeScore * 100));

  const getTierColor = () => {
    if (percent < 30) return 'var(--emerald)';
    if (percent < 60) return 'var(--amber)';
    return 'var(--rose)';
  };

  const getTierText = () => {
    if (percent < 30) return 'Low AI Likelihood';
    if (percent < 60) return 'Moderate Uncertainty';
    return 'High Manipulation Likelihood';
  };

  return (
    <div
      className="confidence-meter-container"
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: '8px',
        width: '100%',
        padding: '12px 16px',
        background: 'var(--bg-tertiary)',
        border: '1px solid var(--border-color)',
        borderRadius: '12px',
      }}
    >
      {/* Header Label and Current Value */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.85rem' }}>
        <span style={{ fontWeight: 600, color: 'var(--text-muted)' }}>{label}</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{ fontSize: '0.8rem', color: getTierColor(), fontWeight: 700 }}>
            {getTierText()}
          </span>
          <span
            className="chip"
            style={{
              background: 'var(--bg-card)',
              color: 'var(--text-main)',
              fontWeight: 800,
              fontSize: '0.85rem',
              border: `1px solid ${getTierColor()}`,
              padding: '2px 8px',
            }}
          >
            {safeToFixed(percent, 1)}%
          </span>
        </div>
      </div>

      {/* Horizontal Gradient Bar */}
      <div
        style={{
          position: 'relative',
          height: '14px',
          width: '100%',
          borderRadius: '7px',
          background: 'linear-gradient(to right, #16a34a 0%, #34d399 25%, #d97706 50%, #f97316 75%, #dc2626 100%)',
          boxShadow: 'inset 0 1px 3px rgba(15, 23, 42, 0.2)',
          overflow: 'visible',
          marginTop: '6px',
          marginBottom: '8px',
        }}
      >
        {/* Needle / Marker Indicator */}
        <div
          style={{
            position: 'absolute',
            top: '-5px',
            bottom: '-5px',
            left: `calc(${percent}% - 4px)`,
            width: '8px',
            borderRadius: '4px',
            background: '#ffffff',
            border: '2px solid var(--text-main)',
            boxShadow: `0 0 8px 2px ${getTierColor()}, 0 2px 4px rgba(15, 23, 42, 0.25)`,
            transition: 'left 0.4s ease',
            zIndex: 2,
          }}
          title={`Manipulation Probability: ${safeToFixed(percent, 1)}%`}
        />
      </div>

      {/* Range Labels Below Bar */}
      {showDetails && (
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            fontSize: '0.75rem',
            color: 'var(--text-dim)',
            fontWeight: 600,
          }}
        >
          <span style={{ color: 'var(--emerald)' }}>Low (0% - 30%)</span>
          <span style={{ color: 'var(--amber)' }}>Medium (30% - 60%)</span>
          <span style={{ color: 'var(--rose)' }}>High (60% - 100%)</span>
        </div>
      )}
    </div>
  );
};
