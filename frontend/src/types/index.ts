/**
 * Cyber Shield AI — shared domain types.
 * Mirrors the FastAPI ScanResult contract (backend/app/schemas).
 */

export type Verdict = 'safe' | 'suspicious' | 'high_risk';
export type ScanType = 'text' | 'url' | 'image' | 'qr';
export type ModelClass = 'safe' | 'spam' | 'phishing' | 'scam';

export interface ScanResult {
  scan_id?: string;
  history_details_saved?: boolean;
  qr_model_confidence?: number | null;
  qr_model_probabilities?: Record<string, number> | null;
  qr_model_verdict?: Verdict | null;
  primary_qr_index?: number | null;

  verdict: Verdict;
  risk_score: number;
  scan_type: ScanType;
  ml_prediction?: ModelClass;
  confidence?: number;
  probabilities?: Record<string, number>;
  processing_time_ms?: number;
  threat_intel?: Record<string, unknown> | null;
  extracted_text?: string | null;
  decoded_data?: string | null;
  message?: string;
  timestamp?: string;

  /** Suspicious indicators found during scan (backend Phase 3+). */
  indicators?: ScanIndicator[];
  /** URLs extracted from the input (backend Phase 3+). */
  extracted_urls?: string[];
  /** Recommended user actions for this verdict (backend Phase 3+). */
  recommended_actions?: string[];

  /** Backend Phase 3 XAI explainability block (optional — absent in demo mode). */
  explanation?: Explanation;
  /** Backend Phase 3 domain intelligence block (optional). */
  domain_info?: DomainInfo;
  /** Per-QR entries from QR scans (optional — only present for QR scan type). */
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
}

export type ContributionDirection = 'positive' | 'negative' | 'neutral';

export interface MLFeatureContribution {
  feature: string;
  contribution: number;      // SHAP value magnitude; sign indicates direction
  direction: ContributionDirection;
}

export type IndicatorSeverity = 'low' | 'medium' | 'high';

export interface ScanIndicator {
  type: string;
  description: string;
  severity: IndicatorSeverity;
  matched_value?: string;
  metadata?: Record<string, unknown>;
}

export interface DomainInfo {
  domain: string;
  is_suspicious?: boolean;
  risk_score?: number;
  reasons?: string[];
  whois?: Record<string, unknown>;
  dns?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface Explanation {
  ml_explanation?: MLFeatureContribution[];
  rule_explanation?: ScanIndicator[];
  threat_intel_explanation?: ScanIndicator[];
  predicted_class?: string;
  confidence?: number;
  shap_available?: boolean;
}

export interface QrCodeEntry {
  qr_model_confidence?: number | null;
  qr_model_probabilities?: Record<string, number> | null;
  qr_model_verdict?: Verdict | null;

  index: number;
  payload: string;
  verdict: Verdict;
  risk_score: number;
  indicators: ScanIndicator[];
  urls: string[];
  type: string;
  explanation?: Explanation;
}

export interface ScanHistoryItem {
  /** Normalised unique scan ID (mirrors backend `scan_id`). Always present
   *  after `ApiClient.getHistory` normalisation; used as the React list key. */
  id: string;
  /** Backend unique scan ID (`GET /api/v1/history` items[].scan_id). */
  scan_id?: string;
  scan_type: ScanType;
  verdict: Verdict;
  risk_score: number;
  /** Top-level confidence from the backend (0.0–1.0); mirrors `result.confidence`. */
  confidence?: number;
  /** First-100-chars input preview from the backend; mirrors `input_data`. */
  input_preview?: string;
  processing_time_ms?: number;
  created_at: string;
  input_data?: { text?: string; url?: string };
  result?: Partial<ScanResult>;
}

export interface PaginatedHistory {
  items: ScanHistoryItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface StatsOverview {
  total_scans: number;
  safe_count: number;
  suspicious_count: number;
  high_risk_count: number;
  [key: string]: unknown;
}

export interface HealthStatus {
  status: string;
  models_loaded?: boolean;
  version?: string;
  checks?: {
    database?: string;
    models?: Record<string, unknown>;
    configuration?: string;
    [key: string]: unknown;
  };
}
