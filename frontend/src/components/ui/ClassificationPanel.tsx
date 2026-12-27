/**
 * Cyber Shield AI — Dynamic Classification Panel.
 *
 * Task 2 / Task 3 / Task 4: shows the classification categories and metrics
 * that are actually relevant to the selected scanner (text, url, image, qr),
 * using ONLY data present in the real backend/model response.
 *
 * Data-accuracy rules enforced here:
 *  - `probabilities` is rendered only when the backend/model actually returned
 *    it. When it is missing the panel shows an explicit "Not available" line
 *    — no fabricated, hardcoded or demo values are invented.
 *  - The backend verdict is authoritative and is always shown as such.
 *  - `confidence` is model confidence; `risk_score` is the backend risk score.
 *    They are never conflated or substituted for one another.
 *  - Demo/offline responses are labelled explicitly so demo data is never
 *    presented as a real scan result.
 */
import { AlertTriangle, Info } from 'lucide-react';
import { useLanguage } from '../../context/LanguageContext';
import { localizeSafetyMessage, localizeSafetyIndicator } from '../../utils/safetyMessages';

import type { ScanResult, Verdict } from '../../types';

interface ClassificationPanelProps {
  /** Full result returned by the scanner (backend verdict is authoritative). */
  result: ScanResult;
  hideConfidence?: boolean;
  /** Scanner type, used to select the relevant categories. */
  scanType?: 'text' | 'url' | 'image' | 'qr';
  /** Original input value (e.g. the scanned URL / text) when known. */
  inputValue?: string | null;
}

/** Model classes relevant per scanner, per the task specification. */
const SCANNER_CLASSES: Record<'text' | 'url' | 'image' | 'qr', string[]> = {
  // Text: Safe / Spam / Phishing / Scam
  text: ['safe', 'spam', 'phishing', 'scam'],
  // URL: Safe / Suspicious / Phishing / Malicious
  url: ['safe', 'phishing'],
  // Image: Safe / Suspicious / Phishing / Scam
  image: ['safe', 'phishing'],
  // QR: Safe / Suspicious / Phishing / Malicious
  qr: ['benign', 'malicious', 'tampered'],
};

function isDemoResult(result: ScanResult): boolean {
  // The API marks offline/demo responses explicitly. Never present them as
  // a real scan result.
  return typeof result.message === 'string' && /demo mode/i.test(result.message);
}

function verdictLabel(verdict: Verdict, t: (key: string) => string): string {
  return t(`verdict.${verdict}`);
}

/** Stable order for probability rows; unknown keys still render. */



export function qrPredictedClass(result: ScanResult): string | null {
  const p = result.qr_model_probabilities;

  if (!p || Object.keys(p).length === 0) return null;

  switch (result.qr_model_verdict) {
    case 'safe': return 'benign';
    case 'high_risk': return 'malicious';
    case 'suspicious': return 'tampered';
    default: return null;
  }
}

export function qrModelConfidence(result: ScanResult): number | null {
  if (!qrPredictedClass(result)) return null;

  const c = result.qr_model_confidence;

  return typeof c === 'number' &&
    Number.isFinite(c) && c >= 0 && c <= 1
      ? c : null;
}



// IMAGE_RISK_BREAKDOWN_V1
// IMAGE_ENGINEERING_V2
function imageMeta(result: ScanResult, type: string): Record<string, unknown> {
  const entry = result.indicators?.find(i => i.type === type) as unknown as
    { metadata?: unknown } | undefined;
  const value = entry?.metadata;
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown> : {};
}

function isFrozenImage(result: ScanResult): boolean {
  return !isDemoResult(result) && !!result.indicators?.some(i =>
    i.type === 'image_fusion_candidate' || i.type === 'image_fusion_unavailable');
}

function validImageScore(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1;
}

function frozenImageProbabilities(result: ScanResult): Record<string, number> | undefined {
  if (!result.indicators?.some(i => i.type === 'image_fusion_candidate')) return undefined;
  const p = result.probabilities?.phishing;
  const q = result.probabilities?.legitimate;
  if (!validImageScore(p) || !validImageScore(q) || Math.abs(p + q - 1) > 1e-5) return undefined;
  return { legitimate: q, phishing: p };
}

function ImageRiskBreakdown({ result }: { result: ScanResult }): JSX.Element {
  const data = imageMeta(result, 'image_risk_breakdown');
  const names: Record<string, string> = {
    image_policy: 'Image policy', ocr_text: 'OCR text model', ocr_url: 'Local URL model',
  };
  const rows: Array<[string, unknown]> = [
    ['image_policy', data.image_policy_score],
    ['ocr_text', data.text_score],
    ['ocr_url', data.url_score],
  ];
  const percent = (value: unknown) => validImageScore(value) ? (value * 100).toFixed(1) + '%' : 'Not evaluated';
  const drivers = Array.isArray(data.dominant_sources)
    ? data.dominant_sources.filter((x): x is string => typeof x === 'string' && Object.prototype.hasOwnProperty.call(names, x)).map(x => names[x])
    : [];
  return (
    <div className="space-y-2 rounded-lg border border-border bg-card p-3">
      <h4 className="font-semibold text-text">Why this risk result?</h4>
      {data.rule === 'max' && validImageScore(data.overall_risk_score) &&
       validImageScore(data.image_policy_score) && data.overall_risk_score === result.risk_score ? (
        <>
          {rows.map(([key, value]) => (
            <div key={key} className="flex justify-between gap-3 text-sm">
              <span className="text-text-secondary">{names[key]}</span>
              <span className="font-mono text-text">{key === 'ocr_text' && data.text_analysis_incomplete === true && !validImageScore(value)
                ? 'Unavailable' : key === 'ocr_url' && data.url_analysis_incomplete === true && !validImageScore(value)
                ? 'Unavailable' : percent(value)}</span>
            </div>
          ))}
          {drivers.length > 0 && (
            <p className="text-sm text-text">Highest risk source: <strong>{drivers.join(', ')}</strong></p>
          )}
          {data.text_analysis_incomplete === true && <p className="text-xs text-warning">OCR text analysis unavailable.</p>}
          {data.url_analysis_incomplete === true && <p className="text-xs text-warning">URL analysis incomplete; other URLs were still checked.</p>}
          <p className="text-xs text-text-muted">Final risk uses the highest evaluated score. The image policy is a precautionary score, not a probability. Image class probabilities describe the frozen model only.</p>
        </>
      ) : (
        <p className="text-sm text-text-secondary">Risk contributions unavailable for this result. Scan again to see actual contributing scores.</p>
      )}
    </div>
  );
}

export function scannerPrediction(
  result: ScanResult,
  type: 'text' | 'url' | 'image'
): { prediction: string; confidence: number; verdict: Verdict } | null {
  if (isDemoResult(result)) return null;
  if (type === 'image' && isFrozenImage(result)) {
    const prediction = imageMeta(result, 'image_fusion_candidate').model_prediction;
    const probabilities = frozenImageProbabilities(result);
    if ((prediction !== 'legitimate' && prediction !== 'phishing') || !probabilities) return null;
    return { prediction, confidence: probabilities[prediction],
             verdict: prediction === 'phishing' ? 'high_risk' : 'suspicious' };
  }

  let prediction: string | undefined;
  let probabilities: Record<string, number> | undefined;

  if (type === 'image') {
    if (!result.image_cnn_enabled) return null;

    prediction = result.image_cnn_verdict === 'safe'
      ? 'safe'
      : result.image_cnn_verdict === 'high_risk'
      ? 'phishing'
      : undefined;

    probabilities = result.image_cnn_probabilities;
  } else {
    prediction = result.ml_prediction
      ?? result.explanation?.predicted_class;
    probabilities = result.probabilities;
  }

  if (!prediction || !probabilities) return null;

  prediction = prediction.toLowerCase();

  const allowed = type === 'text'
    ? ['safe', 'spam', 'phishing', 'scam']
    : ['safe', 'phishing'];

  if (!allowed.includes(prediction)) return null;

  const confidence = probabilities[prediction];

  if (typeof confidence !== 'number' ||
      !Number.isFinite(confidence) ||
      confidence < 0 || confidence > 1) {
    return null;
  }

  const verdict: Verdict = prediction === 'safe'
    ? 'safe'
    : prediction === 'spam'
    ? 'suspicious'
    : 'high_risk';

  return { prediction, confidence, verdict };
}

export function ClassificationPanel({ result, scanType, inputValue, hideConfidence = false }: ClassificationPanelProps): JSX.Element {
  const { t } = useLanguage();

  const type: 'text' | 'url' | 'image' | 'qr' = scanType ?? (result.scan_type as 'text' | 'url' | 'image' | 'qr');
  const frozen = type === 'image' && isFrozenImage(result);
  const categories = frozen ? ['legitimate', 'phishing'] : SCANNER_CLASSES[type] ?? SCANNER_CLASSES.text;

  const model = type === 'qr'
    ? null : scannerPrediction(result, type);

  const probabilities = type === 'qr'
    ? result.qr_model_probabilities
    : type === 'image'
    ? (frozen ? frozenImageProbabilities(result) : result.image_cnn_probabilities)
    : result.probabilities;

  const hasProbabilities = !!probabilities &&
    Object.keys(probabilities).length > 0;

  const confidence = type === 'qr'
    ? qrModelConfidence(result)
    : model?.confidence ?? null;

  const predictedClass = type === 'qr'
    ? qrPredictedClass(result)
    : model?.prediction ?? null;

  const riskPercent =
    typeof result.risk_score === 'number' &&
    Number.isFinite(result.risk_score) &&
    result.risk_score >= 0 &&
    result.risk_score <= 1
      ? result.risk_score * 100 : null;

  const demo = isDemoResult(result);
  const guidanceColor =
    result.verdict === 'safe'
      ? 'text-safe'
      : result.verdict === 'suspicious'
      ? 'text-warning'
      : 'text-danger';

  return (
    <div className="space-y-4">
      {/* Demo notice — demo data is never presented as a real scan result */}
      {demo && (
        <div className="flex items-start gap-2 rounded-lg border border-warning/40 bg-warning/10 p-3 text-xs text-text-secondary">
          <AlertTriangle className="h-4 w-4 shrink-0 text-warning" />
          <span>{t('scanner.demoNotice')}</span>
        </div>
      )}

      {/* Authoritative verdict banner */}
      {type !== 'image' && (
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-card p-3">
        <div className="flex items-center gap-2 min-w-0">
          <Info className="h-4 w-4 shrink-0 text-text-muted" />
          <span className="text-sm text-text-secondary">{t('scanner.authoritativeVerdict')}</span>
        </div>
        <span className={`text-sm font-bold capitalize ${guidanceColor}`}>
          {verdictLabel(result.verdict, t)}
        </span>
      </div>

      )}

      {/* Scanner-specific categories */}
      <div>
        <h4 className="font-semibold text-text mb-2">{t('scanner.classificationCategories')}</h4>
        <div className="flex flex-wrap gap-2">
          {categories.map((category) => (
            <span
              key={category}
              className="rounded-full border border-border bg-muted px-2.5 py-1 text-xs font-medium text-text-secondary"
            >
              {type === 'image' && category === 'safe' ? 'Legitimate' : categoryLabel(category, t)}
            </span>
          ))}
        </div>
      </div>

      {/* Class probabilities — real data only, never fabricated */}
      <div>
        <h4 className="font-semibold text-text mb-2">{frozen ? 'Image model probabilities' : t('scanner.probabilities')}</h4>
        {hasProbabilities ? (
          <div className="space-y-2">
            {Object.entries(probabilities!)
              .sort(([a], [b]) => {
                const order = (key: string) => {
                  const index = categories.indexOf(key);
                  return index < 0 ? categories.length : index;
                };
                return order(a) - order(b);
              })
              .map(([label, prob]) => {
                const p = Number.isFinite(prob) ? Math.max(0, Math.min(1, prob)) : 0;
                return (
                  <div key={label} className="space-y-1">
                    <div className="flex items-center justify-between text-sm">
                      <span className="capitalize text-text-secondary">{type === 'image' && label === 'safe' ? 'Legitimate' : categoryLabel(label, t)}</span>
                      <span className="font-mono font-medium text-text">{(p * 100).toFixed(1)}%</span>
                    </div>
                    <div className="h-2 bg-border rounded-full overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-500"
                        style={{
                          width: `${p * 100}%`,
                          backgroundColor: `var(--color-${(label === 'safe' || label === 'benign') ? 'safe' : label === 'phishing' || label === 'scam' || label === 'malicious' ? 'danger' : label === 'spam' || label === 'suspicious' || label === 'tampered' ? 'warning' : 'primary'})`,
                        }}
                      />
                    </div>
                  </div>
                );
              })}
          </div>
        ) : (
          <p className="text-sm text-text-secondary">
            {t('scanner.notAvailable')}{' '}
            <span className="text-text-muted">({t('scanner.probabilitiesMissingNote')})</span>
          </p>
        )}
        {/* Disclaimer: probabilities are model estimates, not guarantees */}
        <p className="mt-2 text-xs text-text-muted">
          {t('scanner.probabilitiesDisclaimer')}
        </p>
      </div>

      {/* Confidence + predicted class — never confused with risk_score */}
      <div className="grid grid-cols-2 gap-3 text-sm">
        {!hideConfidence && (type !== 'image' || confidence !== null) && (
        <div className="rounded-lg border border-border bg-card p-3">
          <p className="text-xs text-text-muted">{frozen ? 'Image model confidence' : t(type === 'qr' ? 'scanner.qr.modelConfidence' : 'scanner.confidence')}</p>
          <p className="mt-1 font-mono font-medium text-text">
            {confidence !== null ? `${(confidence * 100).toFixed(1)}%` : t('scanner.notAvailable')}
          </p>
        </div>
        )}
        {(type !== 'image' || predictedClass !== null) && (
        <div className="rounded-lg border border-border bg-card p-3">
          <p className="text-xs text-text-muted">{frozen ? 'Image model prediction' : t('scanner.predictedClass')}</p>
          <p className="mt-1 font-medium capitalize text-text">
            {predictedClass ? (type === 'image' && predictedClass === 'safe' ? 'Legitimate' : categoryLabel(predictedClass, t)) : t('scanner.notAvailable')}
          </p>
        </div>
        )}
        <div className="rounded-lg border border-border bg-card p-3">
          <p className="text-xs text-text-muted">{frozen ? 'Overall risk score' : t('scanner.riskScore')}</p>
          <p className="mt-1 font-mono font-medium text-text">{riskPercent !== null ? `${riskPercent.toFixed(1)}%` : t('scanner.notAvailable')}</p>
        </div>

      </div>

      {frozen && <ImageRiskBreakdown result={result} />}

      {/* Detection indicators — only what the backend actually returned */}
      <div>
        <h4 className="font-semibold text-text mb-2">{t('scanner.detectionIndicators')}</h4>
        {result.indicators && result.indicators.length > 0 ? (
          <ul className="space-y-1.5">
            {result.indicators.map((ind, i) => (
              <li key={i} className="flex items-start gap-2 text-sm">
                <span
                  className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${
                    ind.severity === 'high'
                      ? 'bg-danger'
                      : ind.severity === 'medium'
                      ? 'bg-warning'
                      : 'bg-safe'
                  }`}
                />
                <span className="text-text-secondary">
                  <span className="font-medium text-text capitalize">{localizeSafetyIndicator(ind.type, t)}</span>
                  {ind.description ? ` — ${localizeSafetyMessage(ind.description, t)}` : ''}
                </span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-sm text-text-secondary">{t('scanner.notAvailable')}</p>
        )}
      </div>

      {/* Scanner-specific extracted information (only what is supported) */}
      {(type !== 'image' || !!result.extracted_text || !!result.extracted_urls?.length) && (
      <div>
        <h4 className="font-semibold text-text mb-2">{t('scanner.scannerInfo')}</h4>
        <div className="space-y-2 text-sm">
          {type === 'text' && <TextInfo result={result} inputValue={inputValue} />}
          {type === 'url' && <UrlInfo result={result} url={inputValue ?? null} />}
          {type === 'image' && <ImageInfo result={result} />}
          {type === 'qr' && <QrInfo result={result} />}
        </div>
      </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Scanner-specific extracted information (Task 4)                     */
/* ------------------------------------------------------------------ */

function TextInfo({ result, inputValue }: { result: ScanResult; inputValue?: string | null }): JSX.Element {
  const { t } = useLanguage();
  // Prefer the scanner's extracted text; fall back to the original input.
  const text = result.extracted_text ?? inputValue ?? null;
  if (!text) {
    return <p className="text-text-secondary">{t('scanner.notAvailable')}</p>;
  }
  return (
    <div>
      <p className="text-xs text-text-muted mb-1">{t('scanner.messageIndicators')}</p>
      <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-border bg-card p-3 text-sm text-text-secondary">
        {text}
      </pre>
    </div>
  );
}

function UrlInfo({ result, url }: { result: ScanResult; url: string | null }): JSX.Element {
  const { t } = useLanguage();
  const lines: string[] = [];
  if (url) lines.push(`${t('scanner.inputUrl')}: ${url}`);
  if (result.extracted_urls && result.extracted_urls.length > 0) {
    lines.push(`${t('scanner.extractedUrls')}:`);
    result.extracted_urls.forEach((u) => lines.push(`  • ${u}`));
  }
  const domain = extractDomain(url);
  if (domain) lines.push(`${t('scanner.domain')}: ${domain}`);
  if (lines.length === 0) return <p className="text-text-secondary">{t('scanner.notAvailable')}</p>;
  return (
    <div className="space-y-1 text-text-secondary">
      {lines.map((line, i) => (
        <p key={i} className="break-words">{line}</p>
      ))}
    </div>
  );
}

function ImageInfo({ result }: { result: ScanResult }): JSX.Element {
  const { t } = useLanguage();
  const ocr = result.extracted_text ?? null;
  const urls = result.extracted_urls ?? [];
  const hasOcr = !!ocr;
  if (!hasOcr && urls.length === 0) {
    return <p className="text-text-secondary">{t('scanner.notAvailable')}</p>;
  }
  return (
    <div className="space-y-2">
      {hasOcr && (
        <div>
          <p className="text-xs text-text-muted mb-1">{t('scanner.ocrText')}</p>
          <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-border bg-card p-3 text-sm text-text-secondary">
            {ocr}
          </pre>
        </div>
      )}
      {urls.length > 0 && (
        <div>
          <p className="text-xs text-text-muted mb-1">{t('scanner.extractedUrls')}</p>
          <ul className="space-y-1">
            {urls.map((u, i) => (
              <li key={i} className="break-words text-text-secondary">• {u}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

function QrInfo({ result }: { result: ScanResult }): JSX.Element {
  const { t } = useLanguage();
  const decoded = result.extracted_text ?? result.decoded_data ?? null;
  const urls = result.extracted_urls ?? [];
  const qrCodes = result.qr_codes ?? [];
  const hasQr = !!(decoded || (qrCodes && qrCodes.length > 0));
  if (!hasQr && urls.length === 0) {
    return <p className="text-text-secondary">{t('scanner.notAvailable')}</p>;
  }
  return (
    <div className="space-y-2">
      {qrCodes && qrCodes.length > 0 && (
        <div>
          <p className="text-xs text-text-muted mb-1">{t('scanner.qrPayloads')}</p>
          <ul className="space-y-1">
            {qrCodes.map((qr, i) => (
              <li key={i} className="break-words text-text-secondary">
                • {qr.payload}
              </li>
            ))}
          </ul>
        </div>
      )}
      {decoded && (
        <div>
          <p className="text-xs text-text-muted mb-1">{t('scanner.decodedContent')}</p>
          <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-border bg-card p-3 text-sm text-text-secondary">
            {decoded}
          </pre>
        </div>
      )}
      {urls.length > 0 && (
        <div>
          <p className="text-xs text-text-muted mb-1">{t('scanner.destinationUrls')}</p>
          <ul className="space-y-1">
            {urls.map((u, i) => (
              <li key={i} className="break-words text-text-secondary">• {u}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

/** Small helper that reads a domain from an optional URL string. */
function extractDomain(url: string | null): string | null {
  if (!url) return null;
  try {
    const parsed = new URL(url.includes('://') ? url : `http://${url}`);
    return parsed.hostname;
  } catch {
    return null;
  }
}

/** Translate a raw model class / category label into the UI label. */
function categoryLabel(label: string, t: (key: string) => string): string {
  const l = label.toLowerCase();
  const key =
    l === 'benign' ? 'class.benign'
    : l === 'tampered' ? 'class.tampered'
    : l === 'safe' ? 'verdict.safe'
    : l === 'suspicious' ? 'verdict.suspicious'
    : l === 'high_risk' || l === 'highrisk' ? 'verdict.high_risk'
    : l === 'spam' ? 'class.spam'
    : l === 'phishing' ? 'class.phishing'
    : l === 'scam' ? 'class.scam'
    : l === 'malicious' ? 'class.malicious'
    : null;
  if (key) {
    const v = t(key);
    // `translate` falls back to the last key segment when missing; guard so a
    // missing key never renders a raw dotted key as visible UI.
    if (v && v !== key && v !== key.split('.').pop()) return v;
    return label.charAt(0).toUpperCase() + label.slice(1);
  }
  return label.charAt(0).toUpperCase() + label.slice(1);
}

/** Small helper that reads a domain from an optional URL string. */