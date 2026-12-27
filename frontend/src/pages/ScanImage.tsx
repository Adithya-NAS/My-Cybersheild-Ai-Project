/**
 * Cyber Shield AI — Image Scanner Page.
 * Upload an image for OCR + ML analysis.
 */
import { useState, useRef, useEffect } from 'react';
import { Image, Loader2, CheckCircle, AlertCircle, XCircle, Trash2, Upload } from 'lucide-react';
import { useLanguage } from '../context/LanguageContext';
import { localizeSafetyMessage } from '../utils/safetyMessages';
import { api } from '../services/api';
import { Card } from '../components/ui';
import { Button } from '../components/ui';
import { Modal } from '../components/ui';
import { ScanAnalysis } from '../components/ui';
import { SafetyRecommendations } from '../components/ui';
import { ClassificationPanel } from '../components/ui/ClassificationPanel';

import type { ScanResult, Verdict } from '../types';

const VERDICT_ICONS: Record<Verdict, React.ReactNode> = {
  safe: <CheckCircle className="h-6 w-6 text-safe" />,
  suspicious: <AlertCircle className="h-6 w-6 text-warning" />,
  high_risk: <XCircle className="h-6 w-6 text-danger" />,
};

const VERDICT_LABELS: Record<Verdict, string> = {
  safe: 'verdict.safe',
  suspicious: 'verdict.suspicious',
  high_risk: 'verdict.high_risk',
};

const ACCEPTED_TYPES = ['image/png', 'image/jpeg', 'image/jpg', 'image/webp'];
const MAX_SIZE = 10 * 1024 * 1024; // 10MB

export function ScanImage() {
  const { t } = useLanguage();
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<ScanResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showDetails, setShowDetails] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  // IMAGE_ENGINEERING_V2: release image previews and prevent stale scan results.
  const scanInFlight = useRef(false);
  const scanGeneration = useRef(0);
  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);
  useEffect(() => () => {
    scanGeneration.current += 1;
    scanInFlight.current = false;
  }, []);

  const handleFileSelect = (selectedFile: File) => {
    if (scanInFlight.current) return;
    if (selectedFile.size === 0) {
      setError('Empty image file.');
      return;
    }
    if (!ACCEPTED_TYPES.includes(selectedFile.type)) {
      setError(t('scanner.image.errors.invalidType'));
      return;
    }
    if (selectedFile.size > MAX_SIZE) {
      setError(t('scanner.image.errors.tooLarge'));
      return;
    }
    setFile(selectedFile);
    setPreviewUrl(URL.createObjectURL(selectedFile));
    setError(null);
    setResult(null);
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files?.[0]) {
      handleFileSelect(e.target.files[0]);
    }
  };

  const handleClear = () => {
    if (scanInFlight.current) return;
    scanGeneration.current += 1;
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleScan = async () => {
    if (scanInFlight.current) return;
    if (!file) {
      setError(t('scanner.image.errors.noFile'));
      return;
    }

    scanInFlight.current = true;
    const generation = ++scanGeneration.current;
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const res = await verifyFrozenImageResponse(api.scanImage(file));
      if (generation === scanGeneration.current) setResult(res);
    } catch (err) {
      if (generation === scanGeneration.current) setError(err instanceof Error ? err.message : t('common.error'));
    } finally {
      if (generation === scanGeneration.current) {
        scanInFlight.current = false;
        setLoading(false);
      }
    }
  };

  const getVerdictColor = (verdict: Verdict) => {
    switch (verdict) {
      case 'safe': return 'text-safe';
      case 'suspicious': return 'text-warning';
      case 'high_risk': return 'text-danger';
      default: return 'text-text-muted';
    }
  };

  const formatFileSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  return (
    <div className="max-w-3xl mx-auto space-y-6">


      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-text">{t('scanner.image.title')}</h1>
        <p className="text-text-secondary mt-1">{t('scanner.image.desc')}</p>
      </div>

      {/* Upload Card */}
      <Card className="p-6">
        <div className="mb-4">
          <label className="block text-sm font-medium text-text mb-2">{t('scanner.image.inputLabel')}</label>

          {/* Drop Zone */}
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            className={`
              relative border-2 border-dashed rounded-xl p-8 text-center transition-all
              ${dragActive ? 'border-primary bg-primary/5' : 'border-border hover:border-primary/50'}
              ${file ? 'hidden' : ''}
            `}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept={ACCEPTED_TYPES.join(',')}
              onChange={handleInputChange}
              className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
              disabled={loading}
              id="image-upload"
            />
            <label htmlFor="image-upload" className="cursor-pointer">
              <Upload className="h-12 w-12 mx-auto text-text-muted mb-4" strokeWidth={1.5} />
              <p className="text-text-secondary mb-1">{t('scanner.image.dragDrop')}</p>
              <p className="text-sm text-text-muted">{t('scanner.image.formats')}</p>
            </label>
          </div>

          {/* File Preview */}
          {file && previewUrl && (
            <div className="relative group">
              <div className="flex items-center gap-4 p-4 bg-card border border-border rounded-xl">
                <div className="h-16 w-16 rounded-lg overflow-hidden flex-shrink-0 bg-border">
                  <img src={previewUrl} alt="Preview" className="h-full w-full object-cover" />
                </div>
                <div className="flex-1 min-w-0">
                  <p className="font-medium text-text truncate">{file.name}</p>
                  <p className="text-sm text-text-muted">{formatFileSize(file.size)} • {file.type}</p>
                </div>
                <Button variant="ghost" size="sm" onClick={handleClear} disabled={loading} className="text-danger">
                  <Trash2 className="h-5 w-5" />
                </Button>
              </div>
            </div>
          )}

          {error && (
            <p className="mt-3 text-sm text-danger flex items-center gap-1">
              <AlertCircle className="h-4 w-4" />
              {localizeSafetyMessage(error, t, false)}
            </p>
          )}
        </div>

        <div className="flex flex-wrap gap-3">
          <Button
            onClick={handleScan}
            disabled={loading || !file}
            className="flex-1 min-w-[140px]"
            size="lg"
          >
            {loading ? (
              <>
                <Loader2 className="h-5 w-5 animate-spin" />
                {t('common.scanning')}
              </>
            ) : (
              <>
                <Image className="h-5 w-5 mr-2" />
                {t('action.scan')}
              </>
            )}
          </Button>
          {file && (
            <Button variant="secondary" onClick={handleClear} disabled={loading}>
              <Trash2 className="h-5 w-5 mr-2" />
              {t('action.clear')}
            </Button>
          )}
        </div>
      </Card>

      {/* Result Card */}
      {result && (
        <>
          <Card className="p-6 animate-fade-in">
            <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
              {/* Gauge + Verdict */}
              <div className="lg:col-span-1 flex flex-col items-center gap-4 text-center">
                
                <div>
                  <div className="flex items-center justify-center gap-2 mb-2">
                    {VERDICT_ICONS[result.verdict]}
                    <span className="text-xs text-text-muted">Scan Result</span>
                    <span className={`text-xl font-bold ${getVerdictColor(result.verdict)}`}>
                      {t(VERDICT_LABELS[result.verdict])}
                    </span>
                  </div>

                </div>
              </div>

              {/* Probabilities & OCR Text */}
              <div className="lg:col-span-2 space-y-6">
                <ClassificationPanel result={result} scanType="image" />

                {/* Details Modal Trigger */}

                {/* OCR Extracted Text */}
                {result.extracted_text && (
                  <div>
                    <h3 className="font-semibold text-text mb-3">{t('scanner.image.extractedText')}</h3>
                    <div className="bg-card border border-border rounded-lg p-4 max-h-48 overflow-auto">
                      <pre className="text-sm text-text-secondary whitespace-pre-wrap">{result.extracted_text}</pre>
                    </div>
                  </div>
                )}

                {/* Details Modal Trigger */}
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => setShowDetails(true)}
                  className="w-full justify-start"
                >
                  {t('action.viewDetails')}
                </Button>
              </div>

              {/* Safety Precautions */}
              <div className="lg:col-span-1">
                <SafetyRecommendations
                  verdict={result.verdict}
                  scanType={"image" as const}
                  recommendedActions={result.recommended_actions}
                />
              </div>
            </div>
          </Card>

          <p role="note" className="text-xs text-text-muted px-2">{t('safety.localized.46')}</p>

          {/* Analysis Modal */}
          <Modal
            isOpen={showDetails}
            onClose={() => setShowDetails(false)}
            title={t('scanner.image.detailsTitle')}
            size="lg"
          >
            <ScanAnalysis
              result={{
                verdict: result.verdict,
                risk_score: result.risk_score,
                scan_type: result.scan_type,
                indicators: result.indicators,
                extracted_urls: result.extracted_urls,
                recommended_actions: result.recommended_actions,
                explanation: result.explanation,
                domain_info: result.domain_info,
                qr_codes: result.qr_codes,
                ocr_text_detected: result.ocr_text_detected,
                text_ml_score: result.text_ml_score,
                text_ml_verdict: result.text_ml_verdict,
                url_score: result.url_score,
                image_cnn_score: result.image_cnn_score,
                image_cnn_verdict: result.image_cnn_verdict,
                image_cnn_probabilities: result.image_cnn_probabilities,
                image_cnn_enabled: result.image_cnn_enabled,
              }}
            />
          </Modal>
        </>
      )}
    </div>
  );
}
// CYBERSHIELD_FROZEN_IMAGE_V1
async function verifyFrozenImageResponse<T>(pending: Promise<T>): Promise<T> {
  const result = await pending;
  const data = result as unknown as {
    indicators?: Array<{type?: string; metadata?: Record<string, unknown>}>;
    verdict?: string; risk_score?: number; probabilities?: Record<string, number> | null;
    message?: string;
  };
  const validScore = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n) && n >= 0 && n <= 1;
  const marks = data?.indicators?.filter?.(i => i.type === 'image_fusion_candidate' || i.type === 'image_fusion_unavailable');
  const breakdown = data?.indicators?.find?.(i => i.type === 'image_risk_breakdown')?.metadata;
  const risk = data?.risk_score;
  const invalid = () => new Error('Verified image analysis unavailable. No safe verdict can be issued.');
  if (!Array.isArray(data?.indicators) || marks?.length !== 1 ||
      !validScore(risk) || risk < 0.5 || data.verdict !== (risk > 0.7 ? 'high_risk' : 'suspicious') ||
      breakdown?.rule !== 'max' || breakdown.overall_risk_score !== risk ||
      (typeof data.message === 'string' && /demo mode/i.test(data.message))) {
    throw invalid();
  }
  if (marks[0].type === 'image_fusion_candidate') {
    const p = data.probabilities?.phishing;
    const q = data.probabilities?.legitimate;
    const meta = marks[0].metadata;
    if (!validScore(p) || !validScore(q) || Math.abs(p + q - 1) > 1e-5 ||
        meta?.threshold !== 0.4254953337349451 ||
        meta?.model_prediction !== (p >= 0.4254953337349451 ? 'phishing' : 'legitimate')) throw invalid();
  } else if (data.probabilities != null && Object.keys(data.probabilities).length !== 0) {
    throw invalid();
  }
  return result;
}
