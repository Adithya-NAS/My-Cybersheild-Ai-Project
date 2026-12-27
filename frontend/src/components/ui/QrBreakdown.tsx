/**
 * Cyber Shield AI — QR code breakdown panel.
 * Renders per-QR-entry list: payload, verdict badge, risk score, indicators, URLs.
 */
import { useState } from 'react';
import { type ReactNode } from 'react';
import { AlertTriangle } from 'lucide-react';
import { Verdict, type QrCodeEntry } from '../../types';
import { normalizeVerdict } from '../../utils/risk';
import { useLanguage } from '../../context/LanguageContext';

interface QrBreakdownProps {
  /** Per-QR entries from the backend (may be empty array). */
  qr_codes?: QrCodeEntry[];
}

const VERDICT_STYLE: Record<Verdict, string> = {
  safe: 'bg-safe/20 text-safe',
  suspicious: 'bg-warning/20 text-warning',
  high_risk: 'bg-danger/20 text-danger',
};

export function QrBreakdown({ qr_codes }: QrBreakdownProps): ReactNode {
  const { t } = useLanguage();

  const [expandedIndex, setExpandedIndex] = useState<number | null>(null);

  if (!qr_codes || qr_codes.length === 0) {
    return <p className="text-text-secondary text-xs italic">{t('qr.noEntries')}</p>;
  }

  return (
    <div className="space-y-3 pt-4 border-y border-border">
      <h4 className="font-medium text-text mb-3">{t('qr.breakdown')}</h4>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {qr_codes.map((entry, i) => {
          const verdict = normalizeVerdict(entry.verdict);
          const riskPercent = ((entry.risk_score ?? 0) * 100).toFixed(1);
          const isExpanded = expandedIndex === i;
          const unsafeUrl = entry.urls.find((u) => /^(javascript|data|vbscript|mocha|livescript):/i.test(u));
          const hasUnsafe = Boolean(unsafeUrl) || entry.indicators.some((ind) => ind.type === 'unsafe_scheme');
          return (
            <div
              key={entry.index ?? i}
              className={`rounded border p-3 ${
                verdict === 'safe'
                  ? 'bg-safe/20 border-safe/50'
                  : verdict === 'suspicious'
                    ? 'bg-warning/20 border-warning/50'
                    : 'bg-danger/20 border-danger/50'
              }`}
            >
              <div className="flex items-center justify-between mb-2">
                <span className="text-sm font-medium text-text break-all min-w-0">
                  {t('qr.payload')}: {entry.payload}
                </span>
                <span className={`text-xs font-medium rounded-full px-2 py-1 ${VERDICT_STYLE[verdict]}`}>
                  {t(`verdict.${verdict}`)}
                </span>
              </div>
              <div className={`text-xs font-mono ${
                  verdict === 'safe' ? 'text-safe'
                  : verdict === 'suspicious' ? 'text-warning'
                  : 'text-danger'
                }`}>
                {t('qr.riskScore')}: {riskPercent}%
              </div>
              {entry.indicators && entry.indicators.length > 0 && (
                <div className="text-xs text-text-secondary">
                  {t('qr.indicators')}: {entry.indicators.map((ind) => ind.type).join(', ')}
                </div>
              )}
              {entry.urls && entry.urls.length > 0 && (
                <div className="mt-2 text-xs text-text-secondary break-all">
                  <span className="font-medium">{t('qr.urls')}: </span>
                  {entry.urls.map((u, j) => (
                    <span key={j} className="ml-1 text-text-secondary font-mono break-all">
                      {u}
                    </span>
                  ))}
                </div>
              )}
              {hasUnsafe && (
                <div className="mt-2 flex items-start gap-1 text-xs text-danger">
                  <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                  <span>{t('qr.unsafeLinkWarning')}</span>
                </div>
              )}
              {entry.explanation && (
                <div className="mt-2 text-xs text-text-secondary">
                  <button
                    type="button"
                    onClick={() => setExpandedIndex(isExpanded ? null : i)}
                    className="underline cursor-pointer text-primary flex items-center gap-1"
                  >
                    {isExpanded ? 'Hide payload analysis' : 'Show payload analysis'}
                  </button>
                  {isExpanded && (
                    <div className="mt-1 space-y-1">
                      {entry.explanation.predicted_class && (
                        <p className="font-medium text-text">
                          {t('qr.explanationClass')}: {entry.explanation.predicted_class} {typeof entry.explanation.confidence === 'number'
                            ? ` (${(entry.explanation.confidence * 100).toFixed(1)}%)`
                            : ''}
                        </p>
                      )}
                      {entry.explanation.ml_explanation && entry.explanation.ml_explanation.length > 0 && (
                        <ul className="list-disc pl-4 space-y-0.5">
                          {entry.explanation.ml_explanation.slice(0, 5).map((feat, j) => (
                            <li key={j}>{feat.feature}: {feat.direction === 'positive' ? '+' : '-'}{feat.contribution.toFixed(3)}</li>
                          ))}
                        </ul>
                      )}
                      {entry.explanation.rule_explanation && entry.explanation.rule_explanation.length > 0 && (
                        <ul className="list-disc pl-4 space-y-0.5">
                          {entry.explanation.rule_explanation.slice(0, 5).map((rule, j) => (
                            <li key={j}>{rule.description}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
