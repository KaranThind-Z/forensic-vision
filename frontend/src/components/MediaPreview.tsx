import React, { useState } from 'react';
import { Eye, FileQuestion, Layers, Image as ImageIcon, Flame, Crosshair } from 'lucide-react';
import { MediaType } from '../types/analysis';

const API_BASE = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

interface MediaPreviewProps {
  file: File | null;
  mediaType: MediaType;
  previewUrl: string | null;
  annotatedImageUrl?: string | null;
  gradcamUrl?: string | null;
  localizationMaskUrl?: string | null;
}

export const MediaPreview: React.FC<MediaPreviewProps> = ({
  file: _file,
  mediaType,
  previewUrl,
  annotatedImageUrl,
  gradcamUrl,
  localizationMaskUrl,
}) => {
  const [viewMode, setViewMode] = useState<'annotated' | 'original' | 'gradcam' | 'localization'>('annotated');

  const fullAnnotatedUrl = annotatedImageUrl
    ? (annotatedImageUrl.startsWith('http') ? annotatedImageUrl : `${API_BASE}${annotatedImageUrl}`)
    : null;

  const fullGradcamUrl = gradcamUrl
    ? (gradcamUrl.startsWith('http') ? gradcamUrl : `${API_BASE}${gradcamUrl}`)
    : null;

  const fullLocalizationUrl = localizationMaskUrl
    ? (localizationMaskUrl.startsWith('http') ? localizationMaskUrl : `${API_BASE}${localizationMaskUrl}`)
    : null;

  let currentDisplayUrl = previewUrl;
  if (viewMode === 'gradcam' && fullGradcamUrl) {
    currentDisplayUrl = fullGradcamUrl;
  } else if (viewMode === 'localization' && fullLocalizationUrl) {
    currentDisplayUrl = fullLocalizationUrl;
  } else if (viewMode === 'annotated' && fullAnnotatedUrl) {
    currentDisplayUrl = fullAnnotatedUrl;
  }

  return (
    <div className="glass-card">
      <div className="card-title" style={{ justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <Eye className="card-title-icon" size={20} />
          <span>
            2. Media Preview{' '}
            {viewMode === 'gradcam'
              ? '(XceptionNet Grad-CAM)'
              : viewMode === 'localization'
              ? '(DeCLIP Localization Mask)'
              : viewMode === 'annotated' && fullAnnotatedUrl
              ? '(Annotated Inspection)'
              : '(Original)'}
          </span>
        </div>

        {(fullAnnotatedUrl || fullGradcamUrl || fullLocalizationUrl) && mediaType === 'image' && (
          <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
            {fullAnnotatedUrl && (
              <button
                className={`btn-secondary ${viewMode === 'annotated' ? 'active' : ''}`}
                style={{
                  background: viewMode === 'annotated' ? 'rgba(8, 145, 178, 0.12)' : 'var(--bg-tertiary)',
                  borderColor: viewMode === 'annotated' ? 'var(--cyan-primary)' : 'var(--border-color)',
                  color: viewMode === 'annotated' ? 'var(--cyan-primary)' : 'var(--text-main)',
                  fontSize: '0.75rem',
                  padding: '4px 10px'
                }}
                onClick={() => setViewMode('annotated')}
              >
                <Layers size={13} />
                <span>Annotated</span>
              </button>
            )}

            {fullGradcamUrl && (
              <button
                className={`btn-secondary ${viewMode === 'gradcam' ? 'active' : ''}`}
                style={{
                  background: viewMode === 'gradcam' ? 'rgba(220, 38, 38, 0.12)' : 'var(--bg-tertiary)',
                  borderColor: viewMode === 'gradcam' ? 'var(--rose)' : 'var(--border-color)',
                  color: viewMode === 'gradcam' ? 'var(--rose)' : 'var(--text-main)',
                  fontSize: '0.75rem',
                  padding: '4px 10px',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '4px'
                }}
                onClick={() => setViewMode('gradcam')}
              >
                <Flame size={13} style={{ color: viewMode === 'gradcam' ? 'var(--rose)' : 'var(--text-dim)' }} />
                <span>Show Xception heatmap</span>
              </button>
            )}

            {fullLocalizationUrl && (
              <button
                className={`btn-secondary ${viewMode === 'localization' ? 'active' : ''}`}
                style={{
                  background: viewMode === 'localization' ? 'rgba(124, 58, 237, 0.12)' : 'var(--bg-tertiary)',
                  borderColor: viewMode === 'localization' ? 'var(--purple, #7c3aed)' : 'var(--border-color)',
                  color: viewMode === 'localization' ? 'var(--purple, #7c3aed)' : 'var(--text-main)',
                  fontSize: '0.75rem',
                  padding: '4px 10px',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '4px'
                }}
                onClick={() => setViewMode('localization')}
              >
                <Crosshair size={13} style={{ color: viewMode === 'localization' ? 'var(--purple, #7c3aed)' : 'var(--text-dim)' }} />
                <span>Show Manipulation Mask</span>
              </button>
            )}

            <button
              className={`btn-secondary ${viewMode === 'original' ? 'active' : ''}`}
              style={{
                background: viewMode === 'original' ? 'rgba(8, 145, 178, 0.12)' : 'var(--bg-tertiary)',
                borderColor: viewMode === 'original' ? 'var(--cyan-primary)' : 'var(--border-color)',
                color: viewMode === 'original' ? 'var(--cyan-primary)' : 'var(--text-main)',
                fontSize: '0.75rem',
                padding: '4px 10px'
              }}
              onClick={() => setViewMode('original')}
            >
              <ImageIcon size={13} />
              <span>Original</span>
            </button>
          </div>
        )}
      </div>


      <div className="preview-box">
        {currentDisplayUrl ? (
          mediaType === 'image' ? (
            <img src={currentDisplayUrl} alt="Inspection target preview" />
          ) : (
            <video src={currentDisplayUrl} controls style={{ width: '100%', height: '100%' }} />
          )
        ) : (
          <div style={{ textAlign: 'center', color: 'var(--text-dim)', padding: '40px 20px' }}>
            <FileQuestion size={48} style={{ margin: '0 auto 12px', opacity: 0.4 }} />
            <p style={{ fontSize: '0.9rem' }}>No media file loaded for preview.</p>
          </div>
        )}
      </div>
    </div>
  );
};
