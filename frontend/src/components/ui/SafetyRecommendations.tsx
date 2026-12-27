/**
 * Cyber Shield AI — Safety recommendations section.
 *
 * Task 5: Displays verdict-dependent safety guidance for all four scanners.
 * Backend `recommended_actions` take precedence when present; this component
 * renders a fallback set of actions per verdict so every result is actionable.
 */
import { AlertCircle, CheckCircle2, ShieldAlert } from 'lucide-react';
import { useLanguage } from '../../context/LanguageContext';
import { localizeSafetyMessage } from '../../utils/safetyMessages';
import { getSafetyGuidance } from '../../utils/risk';
import type { ScanType, Verdict } from '../../types';

interface SafetyRecommendationsProps {
  /** Backend verdict. */
  verdict: Verdict;
  /** Backend scan type, used to pick scanner-specific precaution wording. */
  scanType?: ScanType;
  /** Backend-recommended actions, if the backend supplied any. */
  recommendedActions?: string[];
  /** Optional custom heading override. */
  heading?: string;
}

const VERDICT_ICON: Record<Verdict, React.ReactNode> = {
  safe: <CheckCircle2 className="h-5 w-5 text-safe" />,
  suspicious: <ShieldAlert className="h-5 w-5 text-warning" />,
  high_risk: <AlertCircle className="h-5 w-5 text-danger" />,
};

export function SafetyRecommendations({
  verdict,
  scanType,
  recommendedActions,
  heading,
}: SafetyRecommendationsProps): JSX.Element {
  const { t } = useLanguage();
  const guidance = getSafetyGuidance(verdict, scanType);
  const actions = (recommendedActions && recommendedActions.length > 0
    ? recommendedActions
    : guidance.actions);

  return (
    <section className="mt-6 rounded-xl border border-border bg-card p-5 space-y-3">
      <div className="flex items-start gap-3">
        <div className="mt-0.5 shrink-0">{VERDICT_ICON[verdict]}</div>
        <div>
          <h3 className="font-semibold text-text">{heading ?? t(guidance.titleKey)}</h3>
          <p className="text-sm text-text-secondary">{t('safety.subtitle')}</p>
        </div>
      </div>
      <ul className="list-disc pl-6 space-y-1.5 text-sm text-text-secondary">
        {actions.map((action, i) => (
          <li key={i}>{localizeSafetyMessage(action, t)}</li>
        ))}
      </ul>
    </section>
  );
}
