import React, { useState } from 'react';
import { ChevronRight, ChevronDown, Wrench } from 'lucide-react';

interface CollapsibleSectionProps {
  title?: string;
  defaultExpanded?: boolean;
  children: React.ReactNode;
}

export const CollapsibleSection: React.FC<CollapsibleSectionProps> = ({
  title = 'View technical forensics details (for experts)',
  defaultExpanded = false,
  children,
}) => {
  const [isExpanded, setIsExpanded] = useState(defaultExpanded);

  return (
    <div
      className="col-12 collapsible-technical-section"
      style={{
        marginTop: '12px',
        marginBottom: '16px',
        width: '100%',
      }}
    >
      {/* Collapsible Header Toggle Bar */}
      <button
        type="button"
        onClick={() => setIsExpanded(!isExpanded)}
        style={{
          width: '100%',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '16px 20px',
          background: isExpanded
            ? 'var(--bg-tertiary)'
            : 'var(--bg-card)',
          border: '1px solid var(--border-color)',
          borderRadius: isExpanded ? '12px 12px 0 0' : '12px',
          cursor: 'pointer',
          color: 'var(--text-main)',
          transition: 'all 0.25s ease',
          outline: 'none',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px', textAlign: 'left' }}>
          {isExpanded ? (
            <ChevronDown size={22} style={{ color: 'var(--cyan-primary)', flexShrink: 0 }} />
          ) : (
            <ChevronRight size={22} style={{ color: 'var(--cyan-primary)', flexShrink: 0 }} />
          )}
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
            <span style={{ fontSize: '1.05rem', fontWeight: 700, letterSpacing: '0.02em', color: 'var(--text-main)' }}>
              {isExpanded ? 'Hide technical forensics details' : `▶ ${title}`}
            </span>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span
            className="chip"
            style={{
              background: 'rgba(8, 145, 178, 0.08)',
              color: 'var(--cyan-primary)',
              border: '1px solid rgba(8, 145, 178, 0.25)',
              fontSize: '0.75rem',
              fontWeight: 800,
              letterSpacing: '0.04em',
            }}
          >
            <Wrench size={12} style={{ marginRight: '4px' }} /> ADVANCED
          </span>
        </div>
      </button>

      {/* Expanded Container */}
      {isExpanded && (
        <div
          style={{
            padding: '20px',
            background: 'var(--bg-card)',
            border: '1px solid var(--border-color)',
            borderTop: 'none',
            borderRadius: '0 0 12px 12px',
            display: 'flex',
            flexDirection: 'column',
            gap: '20px',
          }}
        >
          {children}
        </div>
      )}
    </div>
  );
};
