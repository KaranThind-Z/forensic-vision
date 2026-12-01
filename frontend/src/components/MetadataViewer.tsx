import React from 'react';
import { Database } from 'lucide-react';
import { MediaMetadata } from '../types/analysis';
import { safeToFixed } from '../utils/safeNumber';

interface MetadataViewerProps {
  metadata: MediaMetadata | null;
}

export const MetadataViewer: React.FC<MetadataViewerProps> = ({ metadata }) => {
  if (!metadata) return null;

  const fileSize = metadata.file_size_bytes || 0;
  const mediaTypeStr = metadata.media_type ? metadata.media_type.toUpperCase() : 'UNKNOWN';

  return (
    <div className="glass-card">
      <div className="card-title">
        <Database className="card-title-icon" size={20} />
        <span>Media Stream Metadata</span>
      </div>

      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }} className="mono">
          <tbody>
            <tr style={{ borderBottom: '1px solid var(--border-color)' }}>
              <td style={{ padding: '8px 12px', color: 'var(--text-muted)' }}>Filename</td>
              <td style={{ padding: '8px 12px', color: 'var(--text-main)' }}>{metadata.filename || 'Unknown'}</td>
            </tr>
            <tr style={{ borderBottom: '1px solid var(--border-color)' }}>
              <td style={{ padding: '8px 12px', color: 'var(--text-muted)' }}>Type</td>
              <td style={{ padding: '8px 12px', color: 'var(--text-main)' }}>{mediaTypeStr}</td>
            </tr>
            <tr style={{ borderBottom: '1px solid var(--border-color)' }}>
              <td style={{ padding: '8px 12px', color: 'var(--text-muted)' }}>File Size</td>
              <td style={{ padding: '8px 12px', color: 'var(--text-main)' }}>
                {fileSize.toLocaleString()} bytes ({safeToFixed(fileSize / (1024 * 1024), 2)} MB)
              </td>
            </tr>
            {metadata.width && metadata.height && (
              <tr style={{ borderBottom: '1px solid var(--border-color)' }}>
                <td style={{ padding: '8px 12px', color: 'var(--text-muted)' }}>Resolution</td>
                <td style={{ padding: '8px 12px', color: 'var(--text-main)' }}>{metadata.width} × {metadata.height} px</td>
              </tr>
            )}
            {metadata.duration_seconds && (
              <tr style={{ borderBottom: '1px solid var(--border-color)' }}>
                <td style={{ padding: '8px 12px', color: 'var(--text-muted)' }}>Duration</td>
                <td style={{ padding: '8px 12px', color: 'var(--text-main)' }}>{metadata.duration_seconds} s</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};

