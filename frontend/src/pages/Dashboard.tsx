import React, { useState, useEffect } from 'react';
import { Header } from '../components/Header';
import { MediaUploader } from '../components/MediaUploader';
import { MediaPreview } from '../components/MediaPreview';
import { ValidationCard } from '../components/ValidationCard';
import { MetadataViewer } from '../components/MetadataViewer';
import { DashboardSections } from '../components/DashboardSections';
import { VerdictCard } from '../components/VerdictCard';
import { checkHealth, analyzeImage, analyzeVideo } from '../services/api';
import { AnalysisResponse, HealthResponse, MediaType } from '../types/analysis';

export const Dashboard: React.FC = () => {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [mediaType, setMediaType] = useState<MediaType>('image');
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [analysisResult, setAnalysisResult] = useState<AnalysisResponse | null>(null);

  // Poll or check health on mount
  useEffect(() => {
    const fetchHealth = async () => {
      try {
        const h = await checkHealth();
        setHealth(h);
        setHealthError(null);
      } catch (err: any) {
        setHealthError(err.message || 'Unable to connect to Deepshield AI backend.');
      }
    };
    fetchHealth();
    const interval = setInterval(fetchHealth, 10000);

    // Support demo query param for verification & screenshot documentation
    const params = new URLSearchParams(window.location.search);
    const demoKey = params.get('demo');
    if (demoKey) {
      fetch('/demo_results.json')
        .then((r) => r.json())
        .then((data) => {
          if (data && data[demoKey]) {
            setAnalysisResult(data[demoKey]);
            if (data[demoKey].annotated_image_url) {
              setPreviewUrl(`http://127.0.0.1:8000${data[demoKey].annotated_image_url}`);
            }
          }
        })
        .catch(() => {});
    }

    return () => clearInterval(interval);
  }, []);

  const handleFileSelected = (file: File, type: MediaType) => {
    setSelectedFile(file);
    setMediaType(type);
    setError(null);
    setAnalysisResult(null);

    // Create preview URL
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;

    setIsLoading(true);
    setError(null);

    try {
      let res: AnalysisResponse;
      if (mediaType === 'image') {
        res = await analyzeImage(selectedFile);
      } else {
        res = await analyzeVideo(selectedFile);
      }

      if (res.status === 'error' || !res.scannable) {
        setError(res.message || 'Media was rejected or could not be analyzed.');
      }
      setAnalysisResult(res);
    } catch (err: any) {
      setError(err.message || 'An error occurred while analyzing media.');
      setAnalysisResult(null);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="app-container">
      <Header health={health} healthError={healthError} />

      {/* TOP LEVEL VERDICT SUMMARY CARD (Rendered after analysis) */}
      {analysisResult && <VerdictCard analysis={analysisResult} />}

      <div className="upload-grid">
        <MediaUploader
          onFileSelected={handleFileSelected}
          isLoading={isLoading}
          selectedFile={selectedFile}
          mediaType={mediaType}
          onAnalyze={handleAnalyze}
          error={error}
        />
        <MediaPreview
          file={selectedFile}
          mediaType={mediaType}
          previewUrl={previewUrl}
          annotatedImageUrl={analysisResult?.annotated_image_url}
          gradcamUrl={analysisResult?.gradcam_url}
          localizationMaskUrl={analysisResult?.localization_mask_url}
        />
      </div>

      <div className="col-12">
        <ValidationCard analysis={analysisResult} />
      </div>

      {analysisResult?.metadata && (
        <div className="col-12">
          <MetadataViewer metadata={analysisResult.metadata} />
        </div>
      )}

      <div className="dashboard-grid">
        <DashboardSections analysis={analysisResult} />
      </div>
    </div>
  );
};

