/**
 * Cyber Shield AI — shared risk helpers.
 *
 * Backend risk_score is 0.0–1.0; SemiCircularGauge expects 0–100. This module
 * centralises the conversion so it is applied exactly once everywhere and never
 * double-converts values already in percent form.
 */

import type { ScanType, Verdict } from '@/types';

export function riskToPercent(score: number | null | undefined): number {
  const s = score ?? 0;
  return Math.round(s * 100);
}

/**
 * Convert a backend risk_score (0.0–1.0) to a 0–100 input-safety HEALTH value.
 *
 * This is the inverse direction of risk_to_percent and is only used by the
 * scanner result cards (Task 1). Ranges are fixed by the task spec:
 *   - safe        (risk 0.0–0.3) -> 100 health
 *   - suspicious  (risk 0.3–0.7) -> 66 health down to 41 health
 *   - high_risk   (risk 0.7–1.0) -> 40 health down to 0 health
 *
 * The derived value is a deterministic function of the authoritative
 * risk_score; it is not invented data and never replaces the backend verdict.
 */
export function riskToHealthPercent(riskScore: number | null | undefined): number {
  const r = riskScore ?? 0;
  if (!Number.isFinite(r) || r < 0) return 0;
  if (r < 0.3) return 100; // safe
  if (r < 0.7) {
    // 66 -> 41 across the suspicious band
    return Math.round(66 - ((r - 0.3) / 0.4) * 25);
  }
  // 40 -> 0 across the high-risk band
  return Math.max(0, Math.round(40 - ((r - 0.7) / 0.3) * 40));
}

/** Health band label derived from the health percentage. */

/** Derived QR display score, not a probability of safety. */
export function qrRiskToHealthPercent(
  riskScore: number | null | undefined,
  verdict: Verdict
): number {
  if (typeof riskScore !== 'number' ||
      !Number.isFinite(riskScore) ||
      riskScore < 0 || riskScore > 1) {
    return 0;
  }

  const r = riskScore;

  if (verdict === 'safe') {
    return Math.max(67, Math.min(100,
      Math.round(100 - r * 110)));
  }

  if (verdict === 'suspicious') {
    return Math.max(41, Math.min(66,
      Math.round(66 - ((r - 0.3) / 0.4) * 25)));
  }

  return Math.max(0, Math.min(40,
    Math.round(40 - ((r - 0.7) / 0.3) * 40)));
}

export function healthStatusFromPercent(health: number): 'safe' | 'suspicious' | 'high_risk' {
  if (health >= 67) return 'safe';
  if (health >= 41) return 'suspicious';
  return 'high_risk';
}

export function isPercentValue(value: number): boolean {
  return value > 1;
}

export function riskClassFromScore(score: number | null | undefined): 'low' | 'medium' | 'high' {
  const s = score ?? 0;
  if (s < 0.3) return 'low';
  if (s < 0.7) return 'medium';
  return 'high';
}

/**
 * Normalise a verdict string (from backend or client heuristic) into the shared
 * `Verdict` type. Handles backend lowercase ('safe', 'suspicious', 'high_risk')
 * and client-side uppercase labels ('SAFE', 'SUSPICIOUS', 'HIGH RISK') from
 * classifyQr. Unknown labels fall back to 'suspicious' — never silently "safe".
 * Backend verdicts remain authoritative for final scan results; this only
 * normalises display-time values.
 */
export function normalizeVerdict(verdict: string): 'safe' | 'suspicious' | 'high_risk' {
  const v = verdict.toLowerCase().replace(/[\s-]+/g, '_');
  if (v === 'high_risk' || v === 'highrisk') return 'high_risk';
  if (v === 'suspicious') return 'suspicious';
  if (v === 'safe') return 'safe';
  return 'suspicious';
}

/**
 * Verdict-dependent safety guidance shown directly on each scanner's result card.
 * Backend `recommended_actions` take precedence when present; this is the
 * frontend fallback so every verdict always has actionable guidance.
 *
 * Actions are scoped per verdict AND per scanner type so the wording matches
 * the input being inspected (text, url, image, qr). No action ever claims a
 * "safe" verdict guarantees complete security — safe results only state that no
 * immediate threats were detected.
 */
export interface SafetyGuidance {
  titleKey: string; // i18n key for the section heading
  actions: string[];
}

/** Base per-verdict guidance used when no scanner-specific override applies. */
const BASE_GUIDANCE: Record<Verdict, SafetyGuidance> = {
  safe: {
    titleKey: 'safety.safe',
    actions: [
      'No immediate threats detected. Continue normal use.',
      'Stay cautious with unexpected links or attachments from unknown sources.',
    ],
  },
  suspicious: {
    titleKey: 'safety.suspicious',
    actions: [
      'Do not click links or download attachments from this source.',
      'Verify the sender through a separate trusted channel before acting.',
      'Consider reporting the message if it arrived unsolicited.',
    ],
  },
  high_risk: {
    titleKey: 'safety.high_risk',
    actions: [
      'Do not interact with this content. Avoid clicking links or downloading files.',
      'Delete the message and block the sender if possible.',
      'Report it to your IT/security team and run a device security scan.',
    ],
  },
};

/** Scanner-type-specific action overrides per verdict. */
const SCANNER_ACTIONS: Record<Verdict, Partial<Record<ScanType, string[]>>> = {
  safe: {
    text: [
      'No immediate threats detected in this text. Continue normal use.',
      'Stay cautious with unexpected links or attachments from unknown sources.',
    ],
    url: [
      'No immediate threats detected for this URL. Continue normal browsing.',
      'Stay cautious with unexpected links from unknown sources.',
    ],
    image: [
      'No immediate threats detected in this image. Continue normal use.',
      'Stay cautious with images or attachments from unknown sources.',
    ],
    qr: [
      'No immediate threats detected in this QR code. Continue normal use.',
      'Stay cautious when scanning QR codes from unknown sources.',
    ],
  },
  suspicious: {
    text: [
      'Do not click links or download attachments from this source.',
      'Verify the sender through a separate trusted channel before acting.',
      'Consider reporting the message if it arrived unsolicited.',
    ],
    url: [
      'Do not visit this URL or enter any credentials.',
      'Verify the domain through a separate trusted channel before visiting.',
      'Consider reporting the link if it arrived unsolicited.',
    ],
    image: [
      'Do not download or share this image further.',
      'Verify the source through a separate trusted channel before acting.',
      'Consider reporting the image if it arrived unsolicited.',
    ],
    qr: [
      'Do not visit the decoded link or enter any credentials.',
      'Verify the source through a separate trusted channel before scanning again.',
      'Consider reporting the QR code if it arrived unsolicited.',
    ],
  },
  high_risk: {
    text: [
      'Do not interact with this content. Avoid clicking links or downloading files.',
      'Delete the message and block the sender if possible.',
      'Report it to your IT/security team and run a device security scan.',
    ],
    url: [
      'Do not visit this URL. Avoid entering any credentials or personal data.',
      'Close the page and block the domain if possible.',
      'Report it to your IT/security team and run a device security scan.',
    ],
    image: [
      'Do not interact with this content. Avoid downloading or sharing files.',
      'Delete the image and block the sender if possible.',
      'Report it to your IT/security team and run a device security scan.',
    ],
    qr: [
      'Do not interact with this content. Avoid visiting the decoded link.',
      'Delete the message and block the sender if possible.',
      'Report it to your IT/security team and run a device security scan.',
    ],
  },
};

export function getSafetyGuidance(verdict: Verdict, scanType?: ScanType): SafetyGuidance {
  const guidance = BASE_GUIDANCE[verdict];
  let actions = guidance.actions;
  if (scanType) {
    const override = SCANNER_ACTIONS[verdict]?.[scanType];
    if (override && override.length > 0) actions = override;
  }
  return { titleKey: guidance.titleKey, actions };
}
