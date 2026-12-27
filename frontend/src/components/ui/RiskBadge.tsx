/**
 * Cyber Shield AI — RiskBadge primitive.
 * Maps verdicts to exact palette tokens: SAFE=#39A86B, SUSPICIOUS=#DFA344, HIGH_RISK=#D95353.
 */
import { type Verdict } from '../../types';
import { useLanguage } from '../../context/LanguageContext';

interface RiskBadgeProps {
  verdict: Verdict;
  size?: 'sm' | 'md' | 'lg';
  showLabel?: boolean;
  className?: string;
}

const VERDICT_CONFIG: Record<Verdict, { bg: string; text: string; labelKey: string }> = {
  safe: { bg: 'var(--color-safe)', text: '#ffffff', labelKey: 'badge.safe' },
  suspicious: { bg: 'var(--color-warning)', text: '#101010', labelKey: 'badge.suspicious' },
  high_risk: { bg: 'var(--color-danger)', text: '#ffffff', labelKey: 'badge.highRisk' },
};

const SIZE_CLASSES = {
  sm: 'px-2 py-0.5 text-xs gap-1',
  md: 'px-3 py-1 text-sm gap-1.5',
  lg: 'px-4 py-1.5 text-base gap-2',
};

export function RiskBadge({
  verdict,
  size = 'md',
  showLabel = true,
  className = '',
}: RiskBadgeProps) {
  const { bg, text, labelKey } = VERDICT_CONFIG[verdict];
  const { t } = useLanguage();

  return (
    <span
      className={`inline-flex items-center font-semibold rounded-full ${SIZE_CLASSES[size]} ${className}`}
      style={{ backgroundColor: bg, color: text } as React.CSSProperties}
    >
      <span className="relative flex h-2 w-2 rounded-full shrink-0" style={{ backgroundColor: text }} />
      {showLabel && <span>{t(labelKey)}</span>}
    </span>
  );
}