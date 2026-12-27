/**
 * Cyber Shield AI — Scan analysis modal with Analysis/Raw JSON tabs.
 * Composes ExplanationPanel, DomainInfoPanel, QrBreakdown across two tab views.
 * Displays recommended actions and key indicators for every scan type.
 */
import { type ReactNode, useState } from 'react';
import { Loader2 } from 'lucide-react';
import type { Verdict, MLFeatureContribution, ScanIndicator, DomainInfo, QrCodeEntry } from '../../types';
import { ExplanationPanel } from './ExplanationPanel';
import { DomainInfoPanel } from './DomainInfoPanel';
import { QrBreakdown } from './QrBreakdown';
import { useLanguage } from '../../context/LanguageContext';
import { localizeSafetyMessage, localizeSafetyIndicator } from '../../utils/safetyMessages';
import { Tabs, TabsList, TabsTrigger, TabsContent } from './Tabs';

interface ScanAnalysisProps {
  /** Backend result (may have explanation/domain_info/qr_codes). */
  result: {
    verdict: Verdict;
    risk_score: number;
    scan_type: string;
    indicators?: ScanIndicator[];
    extracted_urls?: string[];
    recommended_actions?: string[];
    explanation?: {
      ml_explanation?: MLFeatureContribution[];
      rule_explanation?: ScanIndicator[];
      threat_intel_explanation?: ScanIndicator[];
      predicted_class?: string;
      confidence?: number;
      shap_available?: boolean;
    };
    domain_info?: DomainInfo;
    qr_codes?: QrCodeEntry[];
    /** Per-evidence scores from image scans (optional — image scan type only). */
    ocr_text_detected?: boolean;
    text_ml_score?: number;
    text_ml_verdict?: string;
    url_score?: number;
    image_cnn_score?: number;
    image_cnn_verdict?: string;
    image_cnn_probabilities?: Record<string, number>;
    image_cnn_enabled?: boolean;
  };
  /** Shown when the backend is down / no result yet. */
  isLoading?: boolean;
}

const VERDICT_STYLE: Record<'low' | 'medium' | 'high', string> = {
  low: 'bg-safe/20 text-safe',
  medium: 'bg-warning/20 text-warning',
  high: 'bg-danger/20 text-danger',
};

export function ScanAnalysis({ result, isLoading = false }: ScanAnalysisProps): ReactNode {
  const { t } = useLanguage();
  const [, setTab] = useState<'analysis' | 'raw'>('analysis');

  // Fallback when result is not yet available
  if (isLoading) {
    return (
      <div className="space-y-4 text-center">
        <p>{t('scanner.text.scanning')}</p>
        <Loader2 className="h-6 w-6 mx-auto animate-spin" />
      </div>
    );
  }

  if (!result) return null;

  const renderRawJson = () => (
    <pre className="bg-card border border-border rounded-lg p-4 text-xs text-text-secondary overflow-auto max-h-96">
      {JSON.stringify(result, null, 2)}
    </pre>
  );

  const renderRecommendedActions = () => {
    const actions = result.recommended_actions;
    if (!actions || actions.length === 0) return null;
    return (
      <div className="space-y-3 pt-4 border-y border-border">
        <h4 className="font-medium text-text mb-3">{t('recommendedActions')}</h4>
        <ul className="list-disc pl-5 space-y-1 text-sm text-text-secondary">
          {actions.map((a, i) => (
            <li key={i}>{localizeSafetyMessage(a, t)}</li>
          ))}
        </ul>
      </div>
    );
  };

  const renderKeyIndicators = () => {
    const indicators = result.indicators;
    if (!indicators || indicators.length === 0) return null;
    return (
      <div className="space-y-3 pt-4 border-y border-border">
        <h4 className="font-medium text-text mb-3">{t('keyIndicators')}</h4>
        <div className="flex flex-wrap gap-2">
          {indicators.map((ind, i) => {
            const sev = (ind.severity ?? 'low') as 'low' | 'medium' | 'high';
            return (
              <span
                key={i}
                className={`inline-flex items-center rounded text-xs font-medium px-2 py-1 ${VERDICT_STYLE[sev]}`}
              >
                <span className="flex h-2 w-2 rounded-full shrink-0 mr-2"
                      style={{ backgroundColor: sev === 'low' ? 'var(--color-safe)' : sev === 'medium' ? 'var(--color-warning)' : 'var(--color-danger)' }} />
                {localizeSafetyIndicator(ind.type, t)}
                {ind.matched_value && (
                  <span className="ml-2 text-text-secondary">{ind.matched_value}</span>
                )}
              </span>
            );
          })}
        </div>
      </div>
    );
  };

  const renderExtractedUrls = () => {
    const urls = result.extracted_urls;
    if (!urls || urls.length === 0) return null;
    return (
      <div className="space-y-3 pt-4 border-y border-border">
        <h4 className="font-medium text-text mb-3">{t('extractedUrls')}</h4>
        <ul className="list-disc pl-5 space-y-1 text-sm text-text-secondary">
          {urls.map((u, i) => (
            <li key={i}>
              <a href={u} target="_blank" rel="noopener noreferrer" className="underline cursor-pointer text-primary hover:text-primary/80">
                {u}
              </a>
            </li>
          ))}
        </ul>
      </div>
    );
  };

  const renderImageEvidence = () => {
    // Only show for image scans that have per-evidence fields
    if (
      result.scan_type !== 'image' &&
      result.ocr_text_detected === undefined &&
      result.image_cnn_score === undefined
    ) {
      return null;
    }
    const hasCnn = result.image_cnn_enabled && result.image_cnn_score !== undefined;
    const hasTextMl = result.text_ml_score !== undefined;
    const hasUrlScore = result.url_score !== undefined && result.url_score > 0;
    if (!hasCnn && !hasTextMl && !hasUrlScore) return null;

    return (
      <div className="space-y-3 pt-4 border-y border-border">
        <h4 className="font-medium text-text mb-3">{t('evidenceBreakdown')}</h4>
        {hasTextMl && (
          <div className="flex items-center justify-between p-3 bg-card border border-border rounded-lg text-sm">
            <span className="text-text-secondary">{t('evidence.textML')}</span>
            <span className="text-text">
              {result.text_ml_verdict ? `${result.text_ml_verdict} ` : ''}
              ({(result.text_ml_score ?? 0).toFixed(2)})
            </span>
          </div>
        )}
        {hasUrlScore && (
          <div className="flex items-center justify-between p-3 bg-card border border-border rounded-lg text-sm">
            <span className="text-text-secondary">{t('evidence.url')}</span>
            <span className="text-text">{result.url_score?.toFixed(2)}</span>
          </div>
        )}
        {hasCnn && (
          <>
            <div className="flex items-center justify-between p-3 bg-card border border-border rounded-lg text-sm">
              <span className="text-text-secondary">{t('evidence.imageCNN')}</span>
              <span className="text-text">
                {result.image_cnn_verdict} ({(result.image_cnn_score ?? 0).toFixed(2)})
              </span>
            </div>
            {result.image_cnn_probabilities && (
              <div className="p-3 bg-card border border-border rounded-lg">
                <p className="text-xs text-text-secondary mb-2">{t('evidence.cnnProbabilities')}</p>
                <div className="space-y-1 text-xs">
                  {Object.entries(result.image_cnn_probabilities).map(([label, prob]) => (
                    <div key={label} className="flex items-center justify-between">
                      <span className="text-text-secondary">{label}</span>
                      <span className="text-text">{prob.toFixed(3)}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    );
  };

  return (
    <div className="space-y-4">
      <Tabs defaultValue="analysis" onValueChange={(v: string) => setTab(v as 'analysis' | 'raw')}>
        <TabsList>
          <TabsTrigger value="analysis">{t('analysis')}</TabsTrigger>
          <TabsTrigger value="raw">{t('rawJson')}</TabsTrigger>
        </TabsList>

        <TabsContent value="analysis">
          <ExplanationPanel
            explanation={result.explanation}
            domain_info={result.domain_info}
            onVerdictToggle={() => {}}
          />
          <DomainInfoPanel domain_info={result.domain_info} />
          {renderRecommendedActions()}
          {renderKeyIndicators()}
          {renderExtractedUrls()}
          {renderImageEvidence()}
          {result.qr_codes && result.qr_codes.length > 0 && (
            <QrBreakdown qr_codes={result.qr_codes} />
          )}
        </TabsContent>

        <TabsContent value="raw">
          {renderRawJson()}
        </TabsContent>
      </Tabs>
    </div>
  );
}
