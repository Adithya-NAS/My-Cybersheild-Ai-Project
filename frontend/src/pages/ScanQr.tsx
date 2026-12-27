import { useState, useRef, useEffect } from 'react';
import { QrCode, Loader2, AlertCircle, Trash2, Scan, Camera, CameraOff, RotateCcw } from 'lucide-react';
import { useLanguage } from '../context/LanguageContext';
import { localizeSafetyMessage } from '../utils/safetyMessages';
import { api } from '../services/api';
import { Card } from '../components/ui';
import { Button } from '../components/ui';

import { SemiCircularGauge } from '../components/ui';

import { Modal } from '../components/ui';
import { QrBreakdown } from '../components/ui';
import { ScanAnalysis } from '../components/ui';
import { SafetyRecommendations } from '../components/ui';
import { ClassificationPanel, qrPredictedClass, qrModelConfidence } from '../components/ui/ClassificationPanel';
import { Tabs, TabsList, TabsTrigger, TabsContent } from '../components/ui/Tabs';
import type { ScanResult } from '../types';
import { getQrContentRows } from '../utils/qrContentDisplay';
import { Html5Qrcode } from 'html5-qrcode';



const ACCEPTED_TYPES = ['image/png', 'image/jpeg', 'image/jpg', 'image/webp'];
const MAX_SIZE = 10 * 1024 * 1024;
const MAX_QR_CHARS = 5000;

function classifyQr(data: string): { category: string; fields: Record<string, string>; risk: 'SAFE' | 'SUSPICIOUS' | 'HIGH RISK' } {
  const trimmed = data.trim();
  if (/^WIFI:/i.test(trimmed)) {
    const m = trimmed.match(/S:([^;]*);/i);
    const sec = trimmed.match(/T:([^;]*);/i);
    const fields: Record<string, string> = {};
    if (m) fields.SSID = m[1];
    if (sec) fields.Security = sec[1] || 'none';
    // Never expose password
    return { category: 'Wi-Fi', fields, risk: 'SAFE' };
  }
  if (/^upi:\/\//i.test(trimmed)) {
    const url = new URL(trimmed.replace(/^upi:\/\//i, 'http://'));
    const params = new URLSearchParams(url.search);
    const fields: Record<string, string> = {};
    if (params.get('pa')) fields['UPI ID'] = params.get('pa')!;
    if (params.get('pn')) fields['Payee'] = params.get('pn')!;
    if (params.get('am')) fields['Amount'] = params.get('am')!;
    if (params.get('tn')) fields['Note'] = params.get('tn')!;
    return { category: 'UPI Payment', fields, risk: 'SAFE' };
  }
  if (/^https?:\/\//i.test(trimmed)) {
    const suspicious = /phish|login|verify|bank|bit\.ly|tinyurl/i.test(trimmed);
    return {
      category: 'URL',
      fields: { URL: trimmed },
      risk: suspicious ? 'HIGH RISK' : 'SAFE',
    };
  }
  // suspicious patterns
  if (/phish|malware|fraud/i.test(trimmed)) {
    return { category: 'Plain Text', fields: { Content: trimmed }, risk: 'HIGH RISK' };
  }
  return { category: 'Plain Text', fields: { Content: trimmed }, risk: 'SAFE' };
}

export function ScanQr() {
  const { t } = useLanguage();
  const [activeTab, setActiveTab] = useState<'upload' | 'camera' | 'data'>('upload');
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [decodedData, setDecodedData] = useState('');
  const [result, setResult] = useState<ScanResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showDetails, setShowDetails] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Camera state
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [decoded, setDecoded] = useState<string | null>(null);
  const [classification, setClassification] = useState<ReturnType<typeof classifyQr> | null>(null);
  const scannerRef = useRef<Html5Qrcode | null>(null);
  const regionId = 'qr-reader-region';

  const handleFileSelect = (selectedFile: File) => {
    if (!ACCEPTED_TYPES.includes(selectedFile.type)) {
      setError(t('scanner.qr.errors.invalidType'));
      return;
    }
    if (selectedFile.size > MAX_SIZE) {
      setError(t('scanner.qr.errors.tooLarge'));
      return;
    }
    setFile(selectedFile);
    setPreviewUrl(URL.createObjectURL(selectedFile));
    setError(null);
    setResult(null);
  };

  const handleDragOver = (e: React.DragEvent) => { e.preventDefault(); e.stopPropagation(); setDragActive(true); };
  const handleDragLeave = (e: React.DragEvent) => { e.preventDefault(); e.stopPropagation(); setDragActive(false); };
  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault(); e.stopPropagation(); setDragActive(false);
    if (!loading && e.dataTransfer.files[0]) handleFileSelect(e.dataTransfer.files[0]);
  };
  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files?.[0]) handleFileSelect(e.target.files[0]);
  };
  const handleClear = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null); setPreviewUrl(null); setDecodedData(''); setResult(null); setError(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleScan = async () => {
    if (activeTab === 'upload') {
      if (!file) { setError(t('scanner.qr.errors.noFile')); return; }
    } else if (activeTab === 'data') {
      if (!decodedData.trim()) { setError(t('scanner.qr.errors.noData')); return; }
      if (decodedData.length > MAX_QR_CHARS) {
        setError('QR data exceeds 5000 character limit');
        return;
      }
    } else {
      if (!decoded) { setError('No QR code detected yet'); return; }
      if (decoded.length > MAX_QR_CHARS) {
        setError('QR data exceeds 5000 character limit');
        return;
      }
    }
    setLoading(true); setError(null); setResult(null);
    try {
      let res: ScanResult;
      if (activeTab === 'upload') res = await api.scanQr(file!);
      else if (activeTab === 'data') res = await api.scanQrData(decodedData);
      else res = await api.scanQrData(decoded!);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : t('common.error'));
    } finally {
      setLoading(false);
    }
  };

  const startCamera = async () => {
    setResult(null);
    setError(null);
    setCameraError(null);
    setDecoded(null);
    setClassification(null);
    try {
      const scanner = new Html5Qrcode(regionId);
      scannerRef.current = scanner;
      await scanner.start(
        { facingMode: 'environment' },
        { fps: 10, qrbox: { width: 250, height: 250 } },
        (decodedText) => {
          setDecoded(decodedText);
          setClassification(classifyQr(decodedText));
          scanner.stop().catch(() => {});
          setCameraActive(false);
        },
        () => { /* ignore scan failures */ }
      );
      setCameraActive(true);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (/Permission|NotAllowed/i.test(msg)) setCameraError('Camera permission denied. Please allow camera access in browser settings.');
      else if (/NotFound|DevicesNotFound/i.test(msg)) setCameraError('No camera found on this device.');
      else if (/NotReadable|TrackStart/i.test(msg)) setCameraError('Camera is already in use by another application.');
      else if (!window.isSecureContext) setCameraError('Camera requires HTTPS or localhost.');
      else setCameraError('Camera startup failed: ' + msg);
      setCameraActive(false);
      scannerRef.current = null;
    }
  };

  const stopCamera = async () => {
    try {
      if (scannerRef.current && cameraActive) await scannerRef.current.stop();
    } catch { /* ignore */ }
    scannerRef.current = null;
    setCameraActive(false);
  };

  const scanAgain = () => {
    setDecoded(null);
    setClassification(null);
    if (cameraActive) stopCamera().then(() => startCamera());
    else startCamera();
  };

  useEffect(() => {
    return () => {
      if (scannerRef.current) {
        scannerRef.current.stop().catch(() => {});
        scannerRef.current = null;
      }
    };
  }, []);


  return (
    <div className="max-w-3xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-text">{t('scanner.qr.title')}</h1>
        <p className="text-text-secondary mt-1">{t('scanner.qr.desc')}</p>
      </div>

      <Tabs value={activeTab} onValueChange={(v) => {
          if (loading) return;
          if (activeTab === 'camera' && v !== 'camera') {
            void stopCamera();
          }
          setResult(null);
          setError(null);
          setShowDetails(false);
          setActiveTab(v as 'upload' | 'camera' | 'data');
        }} className="w-full">
        <TabsList className="grid w-full grid-cols-3">
          <TabsTrigger value="upload">
            <span className="flex items-center justify-center gap-2"><QrCode className="h-4 w-4" />{t('scanner.qr.tab.upload')}</span>
          </TabsTrigger>
          <TabsTrigger value="camera">
            <span className="flex items-center justify-center gap-2"><Camera className="h-4 w-4" />Camera</span>
          </TabsTrigger>
          <TabsTrigger value="data">
            <span className="flex items-center justify-center gap-2"><QrCode className="h-4 w-4" />{t('scanner.qr.tab.data')}</span>
          </TabsTrigger>
        </TabsList>

        {/* Upload Tab */}
        <TabsContent value="upload" className="mt-4">
          <Card className="p-6">
            <div className="mb-4">
              <label className="block text-sm font-medium text-text mb-2">{t('scanner.qr.uploadLabel')}</label>
              <div
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
                className={`relative border-2 border-dashed rounded-xl p-8 text-center transition-all ${dragActive ? 'border-primary bg-primary/5' : 'border-border hover:border-primary/50'} ${file ? 'hidden' : ''}`}
              >
                <input ref={fileInputRef} type="file" accept={ACCEPTED_TYPES.join(',')} onChange={handleInputChange} className="absolute inset-0 w-full h-full opacity-0 cursor-pointer" disabled={loading} id="qr-upload" />
                <label htmlFor="qr-upload" className="cursor-pointer">
                  <QrCode className="h-12 w-12 mx-auto text-text-muted mb-4" strokeWidth={1.5} />
                  <p className="text-text-secondary mb-1">{t('scanner.qr.dragDrop')}</p>
                  <p className="text-sm text-text-muted">{t('scanner.qr.formats')}</p>
                </label>
              </div>
              {file && previewUrl && (
                <div className="relative group">
                  <div className="flex items-center gap-4 p-4 bg-card border border-border rounded-xl">
                    <div className="h-16 w-16 rounded-lg overflow-hidden flex-shrink-0 bg-border">
                      <img src={previewUrl} alt="QR Preview" className="h-full w-full object-cover" />
                    </div>
                    <div className="flex-1 min-w-0">
                      <p className="font-medium text-text truncate">{file.name}</p>
                      <p className="text-sm text-text-muted">{file.type}</p>
                    </div>
                    <Button variant="ghost" size="sm" onClick={handleClear} disabled={loading} className="text-danger">
                      <Trash2 className="h-5 w-5" />
                    </Button>
                  </div>
                </div>
              )}
              {error && (
                <p className="mt-3 text-sm text-danger flex items-center gap-1">
                  <AlertCircle className="h-4 w-4" />{localizeSafetyMessage(error, t, false)}
                </p>
              )}
            </div>
            <div className="flex flex-wrap gap-3">
              <Button onClick={handleScan} disabled={loading || !file} className="flex-1 min-w-[140px]" size="lg">
                {loading ? <><Loader2 className="h-5 w-5 animate-spin" />Analyzing QR...</> : <><Scan className="h-5 w-5 mr-2" />Analyze QR</>}
              </Button>
              {file && <Button variant="secondary" onClick={handleClear} disabled={loading}><Trash2 className="h-5 w-5 mr-2" />{t('action.clear')}</Button>}
            </div>
          </Card>
        </TabsContent>

        {/* Camera Tab */}
        <TabsContent value="camera" className="mt-4">
          <Card className="p-6">
            <div className="mb-4">
              <div id={regionId} className={`w-full rounded-xl overflow-hidden bg-black min-h-[280px] ${decoded ? "hidden" : ""}`} />
              {cameraError && (
                <p className="mt-3 text-sm text-danger flex items-center gap-1">
                  <AlertCircle className="h-4 w-4" />{localizeSafetyMessage(cameraError, t, false)}
                </p>
              )}
              {decoded && (
                <div className="mt-4 p-4 bg-card border border-border rounded-xl space-y-3">
                  <h3 className="font-semibold text-text">
                    QR Scan Details
                  </h3>

                  <p className="text-sm text-text-secondary">
                    Scan method: <strong>Camera</strong>
                  </p>

                  <p className="text-sm text-text-secondary">
                    Content type: <strong>{classification?.category || 'Unknown'}</strong>
                  </p>

                  <div className="rounded-lg border border-border p-3">
                    <p className="text-xs text-text-muted mb-2">
                      Decoded content
                    </p>
                    <p className="text-sm font-mono break-all text-text">
                      {classification?.category === 'Wi-Fi'
                        ? 'Wi-Fi credentials hidden'
                        : decoded}
                    </p>
                  </div>

                  {loading ? (
                    <p className="text-sm text-primary">
                      {t('safety.localized.52')}
                    </p>
                  ) : result ? (
                    <p className="text-sm text-success">
                      {t('safety.localized.51')}
                    </p>
                  ) : error ? (
                    <p className="text-sm text-danger break-words">
                      {t('safety.localized.50')} {localizeSafetyMessage(error, t, false)}
                    </p>
                  ) : (
                    <p className="text-sm text-warning">
                      {t('safety.localized.49')}
                    </p>
                  )}
                </div>
              )}
            </div>
            <div className="flex flex-wrap gap-3">
              {!cameraActive && !decoded && (
                <Button onClick={startCamera} className="flex-1 min-w-[140px]" size="lg">
                  <Camera className="h-5 w-5 mr-2" />Start Camera
                </Button>
              )}
              {cameraActive && (
                <Button onClick={stopCamera} variant="secondary" className="flex-1 min-w-[140px]" size="lg">
                  <CameraOff className="h-5 w-5 mr-2" />Stop Camera
                </Button>
              )}
              {decoded && (
                <Button onClick={scanAgain} disabled={loading} className="flex-1 min-w-[140px]" size="lg">
                  <RotateCcw className="h-5 w-5 mr-2" />Scan Again
                </Button>
              )}
              {decoded && (
                <Button onClick={handleScan} disabled={loading} variant="secondary" className="flex-1 min-w-[140px]" size="lg">
                  {loading ? <><Loader2 className="h-5 w-5 animate-spin" />Analyzing QR...</> : <><Scan className="h-5 w-5 mr-2" />Analyze QR</>}
                </Button>
              )}
            </div>
          </Card>
        </TabsContent>

        {/* Data Tab */}
        <TabsContent value="data" className="mt-4">
          <Card className="p-6">
            <div className="mb-4">
              <label className="block text-sm font-medium text-text mb-2">{t('scanner.qr.dataLabel')}</label>
              <div className="relative">
                <textarea
                  value={decodedData}
                  onChange={(e) => { setDecodedData(e.target.value); setResult(null); setError(null); }}
                  placeholder={t('scanner.qr.dataPlaceholder')}
                  rows={4}
                  className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text placeholder:text-text-muted focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent resize-none"
                  disabled={loading}
                />
              </div>
              {error && <p className="mt-2 text-sm text-danger flex items-center gap-1"><AlertCircle className="h-4 w-4" />{localizeSafetyMessage(error, t, false)}</p>}
      {decodedData.length > MAX_QR_CHARS && (
        <p className="mt-2 text-sm text-danger flex items-center gap-1">
          <AlertCircle className="h-4 w-4" />QR data exceeds 5000 character limit - please trim the input
        </p>
      )}
            </div>
            <div className="flex flex-wrap gap-3">
              <Button onClick={handleScan} disabled={loading || !decodedData.trim()} className="flex-1 min-w-[140px]" size="lg">
                {loading ? <><Loader2 className="h-5 w-5 animate-spin" />Analyzing QR...</> : <><Scan className="h-5 w-5 mr-2" />Analyze QR</>}
              </Button>
              <Button variant="secondary" onClick={() => { setDecodedData(''); setResult(null); setError(null); }} disabled={loading || !decodedData}><Trash2 className="h-5 w-5 mr-2" />{t('action.clear')}</Button>
            </div>
          </Card>
        </TabsContent>
      </Tabs>

      {result && (
        <>
          <Card className="p-6 animate-fade-in">
            <div className="mb-6">
              <h2 className="text-xl font-bold text-text">
                {t('safety.localized.47')}
              </h2>
              <p className="text-sm text-text-secondary mt-1">
                {t('safety.localized.48')}
              </p>
            </div>
          <div className="grid grid-cols-1 md:grid-cols-[200px_minmax(0,1fr)] gap-6">
            <div className="min-w-0 flex flex-col items-center gap-4 text-center">
              {qrModelConfidence(result) !== null &&
                qrPredictedClass(result) &&
                result.qr_model_verdict ? (
                <SemiCircularGauge
                  value={qrModelConfidence(result)! * 100}
                  verdict={result.qr_model_verdict}
                  size={180}
                  thickness={14}
                  label={t('scanner.qr.modelConfidence')}
                  mode="health"
                  showConfidence
                />
              ) : (
                <p className="text-text-muted">
                  {t('scanner.qr.modelConfidence')}: {t('scanner.notAvailable')}
                </p>
              )}
            </div>
            <div className="min-w-0 space-y-6">
              <div className="rounded-xl border border-border bg-card p-4 space-y-3" data-testid="qr-content-types">
                <h3 className="font-semibold text-text">{t('scanner.qr.content.heading')}</h3>
                {getQrContentRows(result).map((row, index) => (
                  <div key={index} className="rounded-lg border border-border p-3 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-sm text-text-secondary">{t('scanner.qr.content.type')}{(result.qr_codes?.length ?? 0) > 1 ? ' #' + (index + 1) : ''}</span>
                      <span className="inline-flex max-w-full rounded-xl bg-[#F47721] px-4 py-2 text-lg font-bold text-[#101010] break-words">{t('scanner.qr.content.' + row.kind)}</span>
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-sm text-text-secondary">{t('scanner.qr.content.security')}</span>
                      <span className={row.verdict === 'high_risk' ? 'font-semibold text-danger' : row.verdict === 'suspicious' ? 'font-semibold text-warning' : row.verdict === 'safe' ? 'font-semibold text-success' : 'text-text-muted'}>
                        {row.verdict === 'unknown' ? t('scanner.qr.content.unavailable') : t('verdict.' + row.verdict)}
                      </span>
                    </div>
                    {row.cue !== 'none' && <p className="text-sm text-warning flex items-start gap-2"><AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />{t('scanner.qr.content.' + row.cue)}</p>}
                  </div>
                ))}
                <p className="text-xs text-text-muted">{t('scanner.qr.content.note')}</p>
              </div>
              <ClassificationPanel result={result} scanType="qr" hideConfidence />
              <div>
                <h3 className="font-semibold text-text mb-4">{t('scanner.qr.extractedText')}</h3>
                <div className="bg-card border border-border rounded-lg p-4 max-h-48 overflow-auto">
                  {result.extracted_text ? (
                    <pre className="text-sm text-text-secondary whitespace-pre-wrap break-all">{result.extracted_text}</pre>
                  ) : (
                    <p className="text-sm text-text-secondary">{t('scanner.qr.noExtractedText')}</p>
                  )}
                </div>
              </div>
              {result.qr_codes && result.qr_codes.length > 0 && (
                <QrBreakdown qr_codes={result.qr_codes} />
              )}
              <Button variant="ghost" size="sm" onClick={() => setShowDetails(true)} className="w-full justify-start">{t('action.viewDetails')}</Button>
            </div>

            <div className="md:col-span-2 min-w-0">
              <SafetyRecommendations
                verdict={result.verdict}
                scanType={"qr" as const}
                recommendedActions={result.recommended_actions}
              />
            </div>
          </div>
        </Card>
        </>
      )}

      <Modal isOpen={showDetails} onClose={() => setShowDetails(false)} title={t('scanner.qr.detailsTitle')} size="lg">
        {result && (
        <ScanAnalysis
          result={{
            verdict: result.verdict,
            risk_score: result.risk_score,
            scan_type: result.scan_type,
            explanation: result.explanation,
            domain_info: result.domain_info,
            qr_codes: result.qr_codes,
            indicators: result.indicators,
            extracted_urls: result.extracted_urls,
            recommended_actions: result.recommended_actions,
          }}
        />
        )}
      </Modal>
    </div>
  );
}