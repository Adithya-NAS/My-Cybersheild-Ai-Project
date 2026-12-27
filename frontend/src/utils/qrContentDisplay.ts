// QR content format and possible scam cues, independent of the security verdict.
type Bag = Record<string, unknown>;
type Kind = 'unknown' | 'upi' | 'wifi' | 'banking' | 'url' | 'text' |
  'contact' | 'email' | 'phone' | 'sms' | 'unsafe' | 'other';
type Verdict = 'safe' | 'suspicious' | 'high_risk' | 'unknown';
type Cue = 'possibleScam' | 'unsafeCue' | 'none';
export type QrDisplayRow = { kind: Kind; verdict: Verdict; cue: Cue };

function bag(value: unknown): Bag {
  return value !== null && typeof value === 'object' ? value as Bag : {};
}
function str(value: unknown): string {
  return typeof value === 'string' ? value : '';
}
function verdictOf(value: unknown): Verdict {
  const v = str(value).toLowerCase().replace(/[ -]/g, '_');
  return v === 'safe' || v === 'suspicious' || v === 'high_risk' ? v : 'unknown';
}
function indicatorTypes(value: unknown): string[] {
  return Array.isArray(value) ? value.map(v => str(bag(v).type).toLowerCase()) : [];
}

export function classifyQrContent(payload: unknown, serverType: unknown,
  verdict: unknown, indicators: unknown): QrDisplayRow {
  const p = str(payload).trim();
  const type = str(serverType).trim().toLowerCase();
  const security = verdictOf(verdict);
  const ind = indicatorTypes(indicators);
  const scheme = p.replace(/[\t\r\n]/g, '');
  let kind: Kind = 'unknown';
  if (/^(javascript|data|vbscript|mocha|livescript):/i.test(scheme) ||
      ind.includes('unsafe_scheme')) {
    kind = 'unsafe';
  } else if (/^upi:\/\//i.test(p) || type === 'upi') {
    kind = 'upi';
  } else if (/^wifi:/i.test(p) || type === 'wifi') {
    kind = 'wifi';
  } else if (/^(https?:\/\/|www\.)/i.test(p) || type === 'url') {
    kind = 'url';
    try {
      const parsed = new URL(/^www\./i.test(p) ? 'https://' + p : p);
      // Content hint only: a bank-related name/path never proves ownership.
      if (/(^|[.\/_-])(bank|banking|netbanking|internetbanking|mobilebanking|sbi|hdfcbank|icicibank|axisbank|kotakbank|canarabank|bankofbaroda)(?=$|[.\/_-])/i.test(parsed.hostname + parsed.pathname)) {
        kind = 'banking';
      }
    } catch { /* malformed URLs are still not certified safe */ }
  } else if (/^(begin:vcard|mecard:)/i.test(p) || type === 'contact') {
    kind = 'contact';
  } else if (/^mailto:/i.test(p) || type === 'email') {
    kind = 'email';
  } else if (/^tel:/i.test(p) || type === 'phone') {
    kind = 'phone';
  } else if (/^(sms|smsto):/i.test(p) || type === 'sms') {
    kind = 'sms';
  } else if (/^[a-z][a-z0-9+.-]*:/i.test(p)) {
    kind = 'other';
  } else if (p || type === 'text') {
    kind = 'text';
  }

  // A specific cue, not a second probability or a replacement for the AI verdict.
  // Do not interpret arbitrary UPI/Wi-Fi credential fields as free-text scam requests.
  const credentialRequest = (kind === 'text' || kind === 'sms' || kind === 'email') &&
    /\b(?:share|send|give|enter|provide|reveal|submit|tell)\s+(?:(?:me|us|your|the|a|an)\s+){0,3}(?:otp|one[- ]time password|pin|password|cvv|card details)\b/i.test(p);
  const deceptiveClaim = (kind === 'text' || kind === 'sms' || kind === 'email') &&
    /\b(?:won|win|claim)\b.{0,90}\b(?:prize|lottery|reward)\b.{0,120}\b(?:fee|pay|payment|otp|password)\b/i.test(p);
  const backendScamCue = ind.some(s => /(?:^|_)(?:phishing|scam|fraud)(?:$|_)/.test(s));
  const cue: Cue = kind === 'unsafe' ? 'unsafeCue' :
    (credentialRequest || deceptiveClaim || backendScamCue) ? 'possibleScam' : 'none';
  return { kind, verdict: security, cue };
}

export function getQrContentRows(value: unknown): QrDisplayRow[] {
  const result = bag(value);
  if (Array.isArray(result.qr_codes) && result.qr_codes.length > 0) {
    return result.qr_codes.map(item => {
      const qr = bag(item);
      return classifyQrContent(qr.payload, qr.type, qr.verdict, qr.indicators);
    });
  }
  // Backward compatibility: only use decoded data, never the filename or old camera state.
  return [classifyQrContent(result.extracted_text, undefined, result.verdict, result.indicators)];
}
