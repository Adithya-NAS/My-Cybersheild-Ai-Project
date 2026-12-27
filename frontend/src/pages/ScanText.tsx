/**
 * Cyber Shield AI — Text Scanner Page.
 * Paste text or type directly for ML analysis.
 */
import { useState } from 'react';
import { Loader2, CheckCircle, AlertCircle, XCircle, Trash2, Copy } from 'lucide-react';
import { useLanguage } from '../context/LanguageContext';
import { api } from '../services/api';
import { Card } from '../components/ui';
import { Button } from '../components/ui';
import { SemiCircularGauge } from '../components/ui';
import { Modal } from '../components/ui';
import { ScanAnalysis } from '../components/ui';
import { SafetyRecommendations } from '../components/ui';
import { ClassificationPanel, scannerPrediction } from '../components/ui/ClassificationPanel';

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

const EXAMPLE_TEXTS = {
  safe: "Hello team, just confirming our meeting at 3 PM today in Conference Room B. Please bring the quarterly reports.",
  suspicious: "URGENT: Your package delivery failed. Click here to reschedule: bit.ly/reschedule-now",
  high_risk: "CONGRATULATIONS! You've won ₹50,00,000! Claim your prize now at www.claim-prize-now.xyz before it expires!",
};

export function ScanText() {
  const { t } = useLanguage();
  const [text, setText] = useState('');
  const [result, setResult] = useState<ScanResult | null>(null);
  const model = result
    ? scannerPrediction(result, 'text')
    : null;
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showDetails, setShowDetails] = useState(false);

  const handleScan = async () => {
    if (!text.trim()) {
      setError(t('scanner.text.errors.empty'));
      return;
    }
    if (text.length > 10000) {
      setError(t('scanner.text.errors.tooLong'));
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const res = await api.scanText(text);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : t('common.error'));
    } finally {
      setLoading(false);
    }
  };

  const handleExample = (type: keyof typeof EXAMPLE_TEXTS) => {
    setText(EXAMPLE_TEXTS[type]);
    setResult(null);
    setError(null);
  };

  const handleClear = () => {
    setText('');
    setResult(null);
    setError(null);
  };

  const handleCopy = () => {
    navigator.clipboard.writeText(text);
  };

  const getVerdictColor = (verdict: Verdict) => {
    switch (verdict) {
      case 'safe': return 'text-safe';
      case 'suspicious': return 'text-warning';
      case 'high_risk': return 'text-danger';
      default: return 'text-text-muted';
    }
  };

  return (
    <div className="max-w-3xl mx-auto space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-text">{t('scanner.text.title')}</h1>
        <p className="text-text-secondary mt-1">{t('scanner.text.desc')}</p>
      </div>

      {/* Input Card */}
      <Card className="p-6">
        <div className="mb-4">
          <label className="block text-sm font-medium text-text mb-2">{t('scanner.text.inputLabel')}</label>
          <div className="relative">
            <textarea
              value={text}
              onChange={(e) => {
                setText(e.target.value);
                if (error) setError(null);
              }}
              placeholder={t('scanner.text.placeholder')}
              rows={8}
              className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text placeholder:text-text-muted focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent resize-none"
              disabled={loading}
              maxLength={10000}
            />
            <div className="absolute bottom-2 right-2 text-xs text-text-muted">
              {text.length}/10000
            </div>
          </div>
          {error && (
            <p className="mt-2 text-sm text-danger flex items-center gap-1">
              <AlertCircle className="h-4 w-4" />
              {error}
            </p>
          )}
        </div>

        <div className="flex flex-wrap gap-3 mb-4">
          <Button
            onClick={handleScan}
            disabled={loading || !text.trim()}
            className="flex-1 min-w-[140px]"
            size="lg"
          >
            {loading ? (
              <>
                <Loader2 className="h-5 w-5 animate-spin" />
                {t('common.scanning')}
              </>
            ) : (
              t('action.scan')
            )}
          </Button>
          <Button variant="secondary" onClick={handleClear} disabled={loading || !text}>
            <Trash2 className="h-5 w-5 mr-2" />
            {t('action.clear')}
          </Button>
          <Button variant="ghost" onClick={handleCopy} disabled={loading || !text}>
            <Copy className="h-5 w-5 mr-2" />
            {t('action.copy')}
          </Button>
        </div>

        {/* Example buttons */}
        <div className="pt-4 border-t border-border">
          <p className="text-sm text-text-secondary mb-3">{t('scanner.text.examples')}</p>
          <div className="flex flex-wrap gap-2">
            {(['safe', 'suspicious', 'high_risk'] as const).map((type) => (
              <Button
                key={type}
                variant="ghost"
                size="sm"
                onClick={() => handleExample(type)}
                disabled={loading}
                className="text-xs"
              >
                {t(`scanner.text.example.${type}`)}
              </Button>
            ))}
          </div>
        </div>
      </Card>

      {/* Result Card */}
      {result && (
        <>
          <Card className="p-6 animate-fade-in">
            <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
              {/* Gauge + Verdict */}
              <div className="lg:col-span-1 flex flex-col items-center gap-4 text-center">
                {model ? (
                  <SemiCircularGauge
                    value={model.confidence * 100}
                    verdict={model.verdict}
                    size={180}
                    thickness={14}
                    label="Model Confidence"
                    mode="health"
                    showConfidence
                  />
                ) : (
                  <p className="text-text-muted">
                    {t('scanner.notAvailable')}
                  </p>
                )}
                <p className="text-sm font-semibold capitalize">
                  {model?.prediction ?? t('scanner.notAvailable')}
                </p>
                <div>
                  <div className="flex items-center justify-center gap-2 mb-2">
                    {VERDICT_ICONS[result.verdict]}
                    <span className="text-xs text-text-muted">{t('scanner.authoritativeVerdict')}</span>
                    <span className={`text-xl font-bold ${getVerdictColor(result.verdict)}`}>
                      {t(VERDICT_LABELS[result.verdict])}
                    </span>
                  </div>

                </div>
              </div>

              {/* Probabilities */}
              <div className="lg:col-span-2 space-y-4">
                <ClassificationPanel
                  result={result}
                  scanType="text"
                  inputValue={text}
                />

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
                  scanType={"text" as const}
                  recommendedActions={result.recommended_actions}
                />
              </div>
            </div>
          </Card>

          {/* Analysis Modal */}
          <Modal
            isOpen={showDetails}
            onClose={() => setShowDetails(false)}
            title={t('scanner.text.detailsTitle')}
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
              }}
            />
          </Modal>
        </>
      )}
    </div>
  );
}