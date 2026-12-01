import React, { useRef, useState } from 'react';
import { UploadCloud, Image as ImageIcon, Video as VideoIcon, AlertCircle, FileCheck } from 'lucide-react';
import { MediaType } from '../types/analysis';
import { safeToFixed } from '../utils/safeNumber';

interface MediaUploaderProps {
  onFileSelected: (file: File, type: MediaType) => void;
  isLoading: boolean;
  selectedFile: File | null;
  mediaType: MediaType;
  onAnalyze: () => void;
  error: string | null;
}

export const MediaUploader: React.FC<MediaUploaderProps> = ({
  onFileSelected,
  isLoading,
  selectedFile,
  mediaType,
  onAnalyze,
  error,
}) => {
  const [isDragOver, setIsDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0];
      processFile(file);
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      processFile(e.target.files[0]);
    }
  };

  const processFile = (file: File) => {
    const ext = file.name.split('.').pop()?.toLowerCase() || '';
    const imageExts = ['jpg', 'jpeg', 'png', 'webp', 'bmp'];
    const videoExts = ['mp4', 'mov', 'avi', 'mkv'];

    if (imageExts.includes(ext)) {
      onFileSelected(file, 'image');
    } else if (videoExts.includes(ext)) {
      onFileSelected(file, 'video');
    } else {
      // Pass file anyway to let server validate or display error
      onFileSelected(file, file.type.startsWith('video') ? 'video' : 'image');
    }
  };

  const formatFileSize = (bytes: number): string => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${safeToFixed(bytes / 1024, 1)} KB`;
    return `${safeToFixed(bytes / (1024 * 1024), 2)} MB`;
  };

  return (
    <div className="glass-card">
      <div className="card-title">
        <UploadCloud className="card-title-icon" size={20} />
        <span>1. Media Ingestion & Upload</span>
      </div>

      <div
        className={`dropzone ${isDragOver ? 'active' : ''}`}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onClick={() => fileInputRef.current?.click()}
      >
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleInputChange}
          accept="image/jpeg,image/png,image/webp,image/bmp,video/mp4,video/quicktime,video/x-msvideo,video/x-matroska"
          style={{ display: 'none' }}
        />

        {selectedFile ? (
          <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
            {mediaType === 'image' ? (
              <ImageIcon className="dropzone-icon" />
            ) : (
              <VideoIcon className="dropzone-icon" />
            )}
            <div className="dropzone-text">{selectedFile.name}</div>
            <div className="dropzone-subtext mono">{formatFileSize(selectedFile.size)}</div>
            <div className="file-pill mono">
              <FileCheck size={12} />
              {mediaType.toUpperCase()} READY
            </div>
          </div>
        ) : (
          <>
            <UploadCloud className="dropzone-icon" />
            <div className="dropzone-text">Drop image or video file here, or click to browse</div>
            <div className="dropzone-subtext">
              Supported Formats: JPG, PNG, WEBP, BMP | MP4, MOV, AVI, MKV
            </div>
          </>
        )}
      </div>

      {error && (
        <div className="alert-banner danger">
          <AlertCircle size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
          <div>{error}</div>
        </div>
      )}

      <button
        className="btn-primary"
        disabled={!selectedFile || isLoading}
        onClick={onAnalyze}
      >
        {isLoading ? (
          <>
            <span className="spinner" />
            <span>Validating & Inspecting Media...</span>
          </>
        ) : (
          <span>Analyze & Validate Media</span>
        )}
      </button>
    </div>
  );
};
