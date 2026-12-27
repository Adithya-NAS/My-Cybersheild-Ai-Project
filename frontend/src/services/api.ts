/**
 * Cyber Shield AI — Typed FastAPI client.
 * Uses the loopback backend and account cookie, without demo fallback.
 */
import type {
  ScanResult,
  ScanHistoryItem,
  PaginatedHistory,
  StatsOverview,
  HealthStatus,
  ScanType,
  Verdict,
} from '../types';

const DEFAULT_BASE_URL = typeof window !== 'undefined' && window.location.hostname === 'localhost'
  ? 'http://localhost:8000' : 'http://127.0.0.1:8000';
export interface AccountUser { id: string; username: string; is_guest: boolean; }
export interface AccountReportCollection<T> { revision: number; reports: T[]; }
async function fetchWithTimeout(
  url: string,
  options: RequestInit = {},
  timeoutMs = 5000,
): Promise<Response> {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(id);
  }
}

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
    public readonly data?: unknown,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

export class ApiClient {
  private baseUrl: string;
  private accountId: string | null = null;

  constructor(baseUrl: string = DEFAULT_BASE_URL) {
    this.baseUrl = DEFAULT_BASE_URL;
    this.setBaseUrl(baseUrl);
  }

  setBaseUrl(url: string): void {
    if (url.replace(/\/$/, '') !== DEFAULT_BASE_URL) throw new Error('Account service requires the local backend');
    this.baseUrl = DEFAULT_BASE_URL;
  }

  setAccount(id: string | null): void { this.accountId = id; }

  async getAccount(): Promise<AccountUser> { return this.request('/auth/me'); }
  async signIn(username: string, password: string, remember: boolean, register = false): Promise<AccountUser> {
    return this.request(register ? '/auth/register' : '/auth/login', {
      method: 'POST', body: JSON.stringify({ username, password, remember }),
    }, 30000);
  }
  async signInGuest(): Promise<AccountUser> { return this.request('/auth/guest', {method: 'POST'}, 30000); }
  async signOut(): Promise<void> { await this.request('/auth/logout', { method: 'POST' }); }
  async changeAccountPassword(current: string, next: string): Promise<void> {
    await this.request('/auth/password', { method: 'POST', body: JSON.stringify({ current, new: next }) }, 30000);
  }
  async getAccountReports<T>(): Promise<AccountReportCollection<T>> {
    return this.request('/account/reports', {}, 30000);
  }
  async saveAccountReports<T>(revision: number, reports: T[]): Promise<{revision: number}> {
    return this.request('/account/reports', {method:'PUT', body:JSON.stringify({revision,reports})}, 30000);
  }

  isDemoMode(): boolean {
    return false;
  }

private async request<T>(
  endpoint: string,
  options: RequestInit = {},
  timeoutMs = 5000,
): Promise<T> {  
    const accountAtStart = this.accountId;
    const accountRequest = !['/auth/me', '/auth/login', '/auth/register', '/auth/guest'].includes(endpoint)
      && !endpoint.startsWith('/health');
    const headers = new Headers(options.headers);
    headers.set('Accept', 'application/json');
    if (!(options.body instanceof FormData) && options.body != null) headers.set('Content-Type', 'application/json');
    if (accountRequest && accountAtStart) headers.set('X-CS-Account', accountAtStart);
    const url = `${this.baseUrl}/api/v1${endpoint}`;
    try {
      const response = await fetchWithTimeout(
        url, { ...options, headers, credentials: 'include', cache: 'no-store' }, timeoutMs
      );
      if (accountRequest && this.accountId !== accountAtStart) throw new ApiError('Account changed', 401);
      if (response.status === 401 && accountRequest) window.dispatchEvent(new Event('cs-auth-expired'));

      // Handle non-JSON responses gracefully
      let data: unknown;
      const contentType = response.headers.get('content-type');
      if (contentType?.includes('application/json')) {
        data = await response.json();
      } else {
        data = await response.text();
      }

      if (!response.ok) {
        const message =
          (data as Record<string, unknown>)?.detail?.toString() ||
          (data as Record<string, unknown>)?.message?.toString() ||
          `HTTP ${response.status}`;
        throw new ApiError(message, response.status, data);
      }

      if (accountRequest && this.accountId !== accountAtStart) throw new ApiError("Account changed", 401);
      return data as T;
        } catch (error) {
      if (error instanceof ApiError) throw error;

      if (error instanceof Error && error.name === 'AbortError') {
        throw new ApiError(
          `Request timed out after ${timeoutMs / 1000} seconds. Please check the backend and try again.`,
          0,
          error,
        );
      }

      throw new ApiError(
        error instanceof Error
          ? `Backend request failed: ${error.message}`
          : 'Backend request failed. Please try again.',
        0,
        error,
      );
    }
}

  // Health
  async healthCheck(): Promise<HealthStatus> {
    return this.request<HealthStatus>('/health');
  }

  // Scans
  async scanText(text: string, options: Record<string, unknown> = {}): Promise<ScanResult> {
    return this.request<ScanResult>('/scan/text', {
      method: 'POST',
      body: JSON.stringify({ text, ...options }),
    }, 60000);
  }

  async scanUrl(url: string, options: Record<string, unknown> = {}): Promise<ScanResult> {
    return this.request<ScanResult>('/scan/url', {
      method: 'POST',
      body: JSON.stringify({ url, ...options }),
    }, 60000);
  }

  async scanImage(file: File, options: Record<string, unknown> = {}): Promise<ScanResult> {
    const formData = new FormData();
    formData.append('file', file);
    Object.entries(options).forEach(([k, v]) => formData.append(k, String(v)));

    return this.request<ScanResult>(
  '/scan/image',
  {
    method: 'POST',
    body: formData,
    headers: {},
  },
  180000,
);
}

  async scanQr(file: File, options: Record<string, unknown> = {}): Promise<ScanResult> {
    const formData = new FormData();
    formData.append('file', file);
    Object.entries(options).forEach(([k, v]) => formData.append(k, String(v)));

    return this.request<ScanResult>('/scan/qr', {
      method: 'POST',
      body: formData,
      headers: {},
    }, 60000);
  }

  async scanQrData(decodedData: string, options: Record<string, unknown> = {}): Promise<ScanResult> {
    const formData = new FormData();
    formData.append('decoded_data', decodedData);
    Object.entries(options).forEach(([k, v]) => formData.append(k, String(v)));

    return this.request<ScanResult>('/scan/qr', {
      method: 'POST',
      body: formData,
      headers: {},
    }, 60000);
  }

  // History
  async getHistory(params: {
    page?: number;
    page_size?: number;
    scan_type?: ScanType;
    verdict?: Verdict;
    start_date?: string;
    end_date?: string;
    search?: string;
    sort_by?: string;
    sort_order?: 'asc' | 'desc';
  } = {}): Promise<PaginatedHistory> {
    const searchParams = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null) searchParams.append(k, String(v));
    });
    const query = searchParams.toString();
    const raw = await this.request<PaginatedHistory>(`/history${query ? `?${query}` : ''}`);
    // Normalise the backend contract (items[].scan_id / confidence /
    // input_preview) onto the frontend shape (id / result.confidence /
    // input_data) so list keys and cell rendering are always defined.
    // Demo-mode payloads already use the frontend shape and pass through.
    const items: ScanHistoryItem[] = (raw.items ?? []).map((item) => {
      const id = item.id ?? item.scan_id;
      const confidence = item.confidence ?? item.result?.confidence;
      const inputPreview = item.input_preview;
      const inputData = item.input_data
        ?? (inputPreview
          ? (item.scan_type === 'url' ? { url: inputPreview } : { text: inputPreview })
          : undefined);
      return {
        ...item,
        id: id ?? '',
        scan_id: item.scan_id ?? id,
        confidence,
        input_preview: inputPreview ?? inputData?.text ?? inputData?.url,
        input_data: inputData,
        result: confidence !== undefined
          ? { ...item.result, confidence }
          : item.result,
      };
    });
    return { ...raw, items };
  }

  async getHistoryDetail(id: string): Promise<ScanResult> {
    return this.request<ScanResult>(`/history/${encodeURIComponent(id)}`);
  }

  async getHistoryItem(id: string): Promise<ScanHistoryItem> {
    return this.request<ScanHistoryItem>(`/history/${id}`);
  }

  async deleteHistoryItem(id: string): Promise<void> {
    await this.request<void>(`/history/${id}`, { method: 'DELETE' });
  }

  // Stats
  async getStatsOverview(): Promise<StatsOverview> {
    return this.request<StatsOverview>('/stats/overview');
  }

  async getStatsTrends(days = 30, interval: 'day' | 'week' | 'month' = 'day'): Promise<unknown> {
    return this.request<unknown>(`/stats/trends?days=${days}&interval=${interval}`);
  }

  async getDetailedStats(): Promise<unknown> {
    return this.request<unknown>('/stats/detailed');
  }

  // VCS (read-only Git status from backend /vcs/status)
  async getVcsStatus(): Promise<{
    available: boolean;
    error: string | null;
    repository_path: string | null;
    repository_name: string | null;
    branch: string | null;
    head_hash: string | null;
    head_full_hash?: string | null;
    head_message: string | null;
    modified: string[];
    added: string[];
    deleted: string[];
    untracked: string[];
    clean: boolean | null;
    recent_commits: { hash: string; message: string; date: string }[];
  }> {
    return this.request<{
      available: boolean;
      error: string | null;
      repository_path: string | null;
      repository_name: string | null;
      branch: string | null;
      head_hash: string | null;
      head_full_hash?: string | null;
      head_message: string | null;
      modified: string[];
      added: string[];
      deleted: string[];
      untracked: string[];
      clean: boolean | null;
      recent_commits: { hash: string; message: string; date: string }[];
    }>('/vcs/status');
  }

  async getStatsSummary(): Promise<unknown> {
    return this.request<unknown>('/stats/summary');
  }

  // Safety Tools (Phase 3)
  async domainAnalysis(url: string): Promise<{
    url: string;
    domain: string;
    indicators: string[];
    risk: string;
    confirmed_phishing: boolean;
    data: Record<string, unknown>;
    note: string;
  }> {
    return this.request('/safety/domain-analysis', {
      method: 'POST',
      body: JSON.stringify({ url }),
    });
  }

  async trackRedirects(url: string, maxRedirects = 5): Promise<{
    start_url: string;
    chain: Array<Record<string, unknown>>;
    final_url: string;
    blocked: boolean;
    auto_opened: boolean;
    note: string;
  }> {
    return this.request('/safety/redirects', {
      method: 'POST',
      body: JSON.stringify({ url, max_redirects: maxRedirects }),
    });
  }

  async phoneReputation(phone: string): Promise<{
    phone: string;
    valid: boolean;
    message: string;
    provider_configured?: boolean;
    limitation?: string;
  }> {
    return this.request('/safety/phone-reputation', {
      method: 'POST',
      body: JSON.stringify({ phone }),
    });
  }
}

// Singleton instance
export const api = new ApiClient();
