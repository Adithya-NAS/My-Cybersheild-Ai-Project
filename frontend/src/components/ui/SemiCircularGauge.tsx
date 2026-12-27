/**
 * Cyber Shield AI — Analog speedometer-style semicircular meter.
 *
 * Two modes:
 *  - 'risk' (default, unchanged): value is a 0–100 RISK score where higher
 *    means worse; renders a single verdict-coloured arc over a neutral track.
 *    Used by the dashboard/analytics backend-health gauges, which must keep
 *    their existing behaviour.
 *  - 'health': value is a 0–100 input-safety HEALTH score where 100 = safe
 *    and 0 = high risk. Renders three THICK fixed colour segments — red
 *    LEFT (0–40 high risk), yellow TOP (41–66 suspicious), green RIGHT
 *    (67–100 safe) — with white gaps between them, on a dark background,
 *    plus a thin needle with a circular centre dot. The needle points to the
 *    segment centre matching the `verdict` category (NOT the raw score):
 *    SAFE → green centre, SUSPICIOUS → yellow centre, PHISHING/HIGH_RISK/
 *    MALICIOUS → red centre. Used by the scanner result cards.
 *
 * Both modes animate the needle and the numeric readout smoothly and respect
 * prefers-reduced-motion.
 */
import { useEffect, useState } from 'react';
interface SemiCircularGaugeProps {
  /** 0–100. Meaning depends on `mode`. */
  value: number;
  status?: 'healthy' | 'degraded' | 'unhealthy' | string;
  verdict?: string;
  size?: number;
  thickness?: number;
  label?: string;
  /** 'risk' (default) vs 'health' (scanner input-safety meter). */
  mode?: 'risk' | 'health';
  showConfidence?: boolean;
}

const SIZE_DEFAULT = 180;

const VERDICT_TO_STATUS: Record<string, 'healthy' | 'degraded' | 'unhealthy'> = {
  safe: 'healthy',
  suspicious: 'degraded',
  high_risk: 'unhealthy',
};

const VERDICT_COLOR: Record<string, string> = {
  safe: '#16A34A', // green
  suspicious: '#EAB308', // yellow/orange
  high_risk: '#DC2626', // red
};

/**
 * Health bands for the scanner input-safety meter. Angles run 180° (left)
 * → 0° (right), mapping score 0→180° and 100→0°.
 *   red   0–40   → 180°→108°   (left)
 *   yellow 41–66 → 108°→61°    (top)
 *   green  67–100 → 61°→0°     (right)
 */

// Each health segment: [startAngle, endAngle] in degrees, separated by small
// white gaps. Red 180→111, gap, yellow 107→65, gap, green 61→0.
const HEALTH_SEGMENTS: Array<{ start: number; end: number; color: string }> = [
  { start: 180, end: 111, color: VERDICT_COLOR.high_risk }, // red, left (0–40)
  { start: 107, end: 65, color: VERDICT_COLOR.suspicious }, // yellow, top (41–66)
  { start: 61, end: 0, color: VERDICT_COLOR.safe }, // green, right (67–100)
];

// White gap arcs drawn between the coloured segments.
const HEALTH_GAPS: Array<{ start: number; end: number }> = [
  { start: 111, end: 107 }, // between red and yellow
  { start: 65, end: 61 }, // between yellow and green
];

// Needle angle driven by verdict category, not by raw score.
// Segment centres: green ≈ 30.5°, yellow ≈ 86°, red ≈ 145.5°.
const VERDICT_NEEDLE_ANGLE: Record<string, number> = {
  safe: 30.5,
  suspicious: 86,
  phishing: 145.5,
  high_risk: 145.5,
  malicious: 145.5,
};

// Needle angle for System Health (risk mode), driven by backend status:
// Healthy → green segment (right), Degraded → yellow segment (top),
// Unhealthy/Offline → red segment (left).
const STATUS_NEEDLE_ANGLE: Record<string, number> = {
  healthy: 30.5,
  degraded: 86,
  unhealthy: 145.5,
};

const DARK_BG_COLOR = '#0f172a';

export function SemiCircularGauge({
  value,
  status,
  verdict,
  size = SIZE_DEFAULT,
  thickness,
  label,
  mode = 'risk',
  showConfidence = false,
}: SemiCircularGaugeProps) {
  const clamped = Math.max(0, Math.min(100, value));

  // Health mode: the incoming value IS the health score.
  const effectiveScore = clamped;

  const derivedStatus =
    status ||
    VERDICT_TO_STATUS[verdict as keyof typeof VERDICT_TO_STATUS] ||
    (effectiveScore >= 80 ? 'healthy' : effectiveScore >= 50 ? 'degraded' : 'unhealthy');

  const statusText =
    derivedStatus === 'healthy'
      ? 'Healthy'
      : derivedStatus === 'degraded'
      ? 'Degraded'
      : 'Critical';

  const statusColor =
    derivedStatus === 'healthy'
      ? VERDICT_COLOR.safe
      : derivedStatus === 'degraded'
      ? VERDICT_COLOR.suspicious
      : VERDICT_COLOR.high_risk;

  const reducedMotion =
    typeof window !== 'undefined' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Animated needle position (0-100) — starts at 0, eases to the value.
  const [animatedScore, setAnimatedScore] = useState(0);

  // Score-based angle (risk mode): 0 → 180° (left), 100 → 0° (right).
  const scoreAngle = 180 - (effectiveScore / 100) * 180;

  // Health mode: needle angle is driven by verdict category, not raw score.
  const needleAngleDeg =
    mode === 'health'
      ? VERDICT_NEEDLE_ANGLE[verdict?.toLowerCase() ?? 'safe'] ?? VERDICT_NEEDLE_ANGLE.safe
      : scoreAngle;

  // Arc geometry
  const cx = size / 2;
  const cy = size * 0.62;
  const r = size * 0.42;
  const stroke = thickness ?? size * 0.16;

  const toRad = (deg: number) => (deg * Math.PI) / 180;
  const arcPath = (startDeg: number, endDeg: number) => {
    const s = toRad(startDeg);
    const e = toRad(endDeg);
    const x1 = cx + r * Math.cos(s);
    const y1 = cy - r * Math.sin(s);
    const x2 = cx + r * Math.cos(e);
    const y2 = cy - r * Math.sin(e);
    const largeArc = Math.abs(startDeg - endDeg) > 180 ? 1 : 0;
    return `M ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2}`;
  };

  // Risk mode (default, System Health): three thick continuous coloured arc
  // segments — red left, yellow top, green right — with white gaps between
  // them. The needle points to the segment matching `status` (not the score).
  const statusNeedleAngleDeg = STATUS_NEEDLE_ANGLE[derivedStatus] ?? STATUS_NEEDLE_ANGLE.safe;

  useEffect(() => {
    if (reducedMotion) {
      setAnimatedScore(clamped);
      return;
    }
    setAnimatedScore(0);
    let start: number | null = null;
    const duration = 900;
    const ease = (t: number) => t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    const frame = (ts: number) => {
      if (!start) start = ts;
      const elapsed = ts - start;
      const p = Math.min(elapsed / duration, 1);
      const eased = ease(p);
      setAnimatedScore(Math.round(effectiveScore * eased));
      if (p < 1) {
        requestAnimationFrame(frame);
      }
    };
    const id = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(id);
  }, [effectiveScore, reducedMotion]);

  const needleLen = r - stroke / 2;
  const healthNx = cx + needleLen * Math.cos((needleAngleDeg * Math.PI) / 180);
  const healthNy = cy - needleLen * Math.sin((needleAngleDeg * Math.PI) / 180);
  const statusNx = cx + needleLen * Math.cos((statusNeedleAngleDeg * Math.PI) / 180);
  const statusNy = cy - needleLen * Math.sin((statusNeedleAngleDeg * Math.PI) / 180);

  const w = size;
  const h = size * 0.78;

  const displayScore = Math.round(animatedScore);
  const safeMode = mode === 'health';

  return (
    <div className="flex flex-col items-center gap-2">
      <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`}>
        <>
          {/* Dark background backdrop (filled semicircle) */}
          <path
            d={arcPath(180, 0) + ` L ${cx} ${cy} Z`}
            fill={DARK_BG_COLOR}
          />
          {/* Three THICK coloured segments: red left, yellow top, green right */}
          {HEALTH_SEGMENTS.map((seg, i) => (
            <path
              key={`seg-${i}`}
              d={arcPath(seg.start, seg.end)}
              fill="none"
              stroke={seg.color}
              strokeWidth={stroke}
              strokeLinecap="round"
            />
          ))}
          {/* WHITE gaps between segments */}
          {HEALTH_GAPS.map((gap, i) => (
            <path
              key={`gap-${i}`}
              d={arcPath(gap.start, gap.end)}
              fill="none"
              stroke="#ffffff"
              strokeWidth={stroke * 0.5}
              strokeLinecap="butt"
            />
          ))}
        </>
        {/* Needle (status-driven in risk/System Health mode; verdict-driven in health mode) */}
        <line
          x1={cx}
          y1={cy}
          x2={mode === 'health' ? healthNx : statusNx}
          y2={mode === 'health' ? healthNy : statusNy}
          stroke="var(--color-text)"
          strokeWidth={2}
          strokeLinecap="round"
          style={{
            transition: reducedMotion ? 'none' : 'all 0.9s cubic-bezier(0.34, 1.56, 0.64, 1)',
          }}
        />
        {/* Circular centre dot */}
        <circle cx={cx} cy={cy} r={stroke * 0.3} fill="var(--color-text)" />
        <circle cx={cx} cy={cy} r={stroke * 0.15} fill="var(--color-card)" />
      </svg>
      <div className="text-center -mt-2">
        <p className="text-3xl font-bold text-text">
          {showConfidence ? `${clamped.toFixed(1)}%` : displayScore}
        </p>
        <p className="text-sm font-medium mt-0.5" style={{ color: statusColor }}>
          {showConfidence
            ? label || 'Model Confidence'
            : safeMode ? `${displayScore}%` : label || statusText}
        </p>
      </div>
    </div>
  );
}
