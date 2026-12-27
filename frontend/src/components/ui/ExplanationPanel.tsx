/**
 * Cyber Shield AI — Explainability panel showing ML feature contributions,
 * rule-based explanations, and threat-intel indicators.
 * Renders ML feature bars, rule indicators, threat-intel indicators,
 * verdict tags, and an optional domain info block.
 */
import { type ReactNode } from 'react';
import { useLanguage } from '../../context/LanguageContext';

interface MLFeatureContribution {
  feature: string;
  contribution: number;
  direction: 'positive' | 'negative' | 'neutral';
}

interface ScanIndicator {
  type: string;
  description: string;
  severity: 'low' | 'medium' | 'high';
  matched_value?: string;
  metadata?: Record<string, unknown>;
}

// Map backend indicator severity (low/medium/high) to verdict styling keys
// used by VERDICT_STYLE / VERDICT_COLOR.
const SEVERITY_TO_VERDICT: Record<'low' | 'medium' | 'high', 'safe' | 'suspicious' | 'high_risk'> = {
  low: 'safe',
  medium: 'suspicious',
  high: 'high_risk',
};

interface ExplanationPanelProps {
  /** Optional backend explanation block (may be absent in demo mode). */
  explanation?: {
    ml_explanation?: MLFeatureContribution[];
    rule_explanation?: ScanIndicator[];
    threat_intel_explanation?: ScanIndicator[];
    predicted_class?: string;
    confidence?: number;
    shap_available?: boolean;
  };
  /** Optional domain info to display alongside. */
  domain_info?: {
    domain: string;
    is_suspicious?: boolean;
    risk_score?: number;
    reasons?: string[];
  };
  onVerdictToggle?: (verdict: string) => void;
}

const VERDICT_STYLE: Record<
  'safe' | 'suspicious' | 'high_risk',
  { bg: string; text: string }
> = {
  safe: { bg: 'bg-safe/20', text: 'text-safe' },
  suspicious: { bg: 'bg-warning/20', text: 'text-warning' },
  high_risk: { bg: 'bg-danger/20', text: 'text-danger' },
};

const VERDICT_COLOR: Record<
  'safe' | 'suspicious' | 'high_risk',
  string
> = {
  safe: 'var(--color-safe)',
  suspicious: 'var(--color-warning)',
  high_risk: 'var(--color-danger)',
};

export function ExplanationPanel({
  explanation,
  domain_info,
  onVerdictToggle,
}: ExplanationPanelProps): ReactNode {
  const { t } = useLanguage();
  const hasML = (explanation?.ml_explanation?.length ?? 0) > 0;
  const hasRule = (explanation?.rule_explanation?.length ?? 0) > 0;
  const hasThreatIntel = (explanation?.threat_intel_explanation?.length ?? 0) > 0;

  // --- ML Feature Contribution Bars ---
  const mlFeatureSection: ReactNode = hasML ? (
    <div className="space-y-3 pt-4 border-y border-border">
      <h4 className="font-medium text-text mb-2">{t('mlExplanation.featureContribution')}</h4>
      <div className="space-y-2">
        {explanation!.ml_explanation!.map((feat, i) => (
          <div
            key={i}
            className="flex items-center justify-between text-sm"
          >
            <span className="text-text capitalize">{feat.feature}</span>
              <div className="flex-1 h-2 rounded-full overflow-hidden bg-border">
                <div
                  className="h-full rounded-full transition-all duration-500"
                  style={{
                    backgroundColor:
                      feat.contribution > 0
                        ? VERDICT_COLOR.safe
                        : VERDICT_COLOR.high_risk,
                    width: `${Math.abs(feat.contribution) * 100}%`,
                  }}
                />
              </div>
              <span className="ml-2 text-right text-xs font-mono">
              {Math.abs(feat.contribution) * 100 | 0}%
            </span>
          </div>
        ))}
      </div>
    </div>
  ) : (
    <p className="pt-4 text-text-secondary text-xs italic">
      {t('shapUnavailable')}
    </p>
  );

  // --- Rule Explanation Indicators ---
  const ruleSection: ReactNode = hasRule ? (
    <div className="space-y-3 pt-4 border-y border-border">
      <h4 className="font-medium text-text mb-2">{t('mlExplanation.ruleExplanation')}</h4>
      <div className="space-y-1">
        {explanation!.rule_explanation!.map((ind, i) => {
          const v = SEVERITY_TO_VERDICT[ind.severity];
          return (
            <div key={i} className={`inline-flex items-center rounded text-xs font-medium ${VERDICT_STYLE[v].bg} ${VERDICT_STYLE[v].text}`}>
              <span className="flex h-2 w-2 rounded-full shrink-0"
                    style={{ backgroundColor: VERDICT_COLOR[v] }} />
              <span className="ml-2">{ind.type}</span>
              {ind.description && (
                <span className="ml-3 text-text-secondary">{ind.description}</span>
              )}
            </div>
          );
        })}
      </div>
    </div>
  ) : null;

  // --- Threat-Intel Explanation Indicators ---
  const threatSection: ReactNode = hasThreatIntel ? (
    <div className="space-y-3 pt-4 border-y border-border">
      <h4 className="font-medium text-text mb-2">{t('mlExplanation.threatIntel')}</h4>
      <div className="space-y-1">
        {explanation!.threat_intel_explanation!.map((ind, i) => {
          const v = SEVERITY_TO_VERDICT[ind.severity];
          return (
            <div key={i} className={`inline-flex items-center rounded text-xs font-medium ${VERDICT_STYLE[v].bg} ${VERDICT_STYLE[v].text}`}>
              <span className="flex h-2 w-2 rounded-full shrink-0"
                    style={{ backgroundColor: VERDICT_COLOR[v] }} />
              <span className="ml-2">{ind.type}</span>
              {ind.description && (
                <span className="ml-3 text-text-secondary">{ind.description}</span>
              )}
            </div>
          );
        })}
      </div>
    </div>
  ) : null;

  // --- Verdict tags if predicted_class exists ---
  const verdictSection: ReactNode = explanation?.predicted_class ? (
    <div className="space-y-2 pt-4 border-y border-border">
      <h4 className="font-medium text-text mb-2">{t('mlExplanation.predictedClass')}</h4>
      <div className="flex flex-wrap gap-2">
        {(['safe', 'suspicious', 'high_risk'] as const).map((v) => (
          <span
            key={v}
            className={`px-2 py-1 rounded text-xs font-medium ${VERDICT_STYLE[v].bg} ${VERDICT_STYLE[v].text}`}
            onClick={() => onVerdictToggle?.(v)}
          >
            {t(`verdict.${v}`)}
          </span>
        ))}
      </div>
    </div>
  ) : null;

  return (
    <div className="space-y-4">
      {mlFeatureSection}
      {ruleSection}
      {threatSection}
      {verdictSection}
      {domain_info && (
        <div>
          <h4 className="font-medium text-text mb-3">{t('domainInfo')}</h4>
          <div className="space-y-2 text-sm text-text-secondary">
            <div>
              <span className="font-medium text-text">{'Domain'}:</span>
              <span className="ml-2 text-text capitalize">{domain_info.domain}</span>
            </div>
            {domain_info.is_suspicious !== undefined && (
              <div>
                <span className="font-medium text-text">{'Suspicious'}:</span>
                <span className="ml-2">{domain_info.is_suspicious ? 'Yes' : 'No'}</span>
              </div>
            )}
            {domain_info.risk_score !== undefined && (
              <div>
                <span className="font-medium text-text">{'Risk score'}:</span>
                <span className="ml-2 text-danger font-mono">{domain_info.risk_score}</span>
              </div>
            )}
            {domain_info.reasons && domain_info.reasons.length > 0 && (
              <div>
                <span className="font-medium text-text">{'Reasons'}:</span>
                <ul className="list-disc pl-3 space-y-1 max-w-xs text-text-secondary">
                  {domain_info.reasons.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}