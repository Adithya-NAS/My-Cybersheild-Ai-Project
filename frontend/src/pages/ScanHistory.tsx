/**
 * Cyber Shield AI — Scan History Page.
 * Paginated history with filters and CSV export.
 */
import { useState, useEffect, useCallback, useRef } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Loader2, Filter, Download, ChevronLeft, ChevronRight, Calendar, Search, X } from 'lucide-react';
import { useLanguage } from '../context/LanguageContext';
import { api } from '../services/api';
import { Card } from '../components/ui';
import { Button } from '../components/ui';
import { Input } from '../components/ui';
import { RiskBadge, Modal, SafetyRecommendations } from '../components/ui';
import { ClassificationPanel } from '../components/ui/ClassificationPanel';
import { getQrContentRows } from '../utils/qrContentDisplay';
import { dayBoundary, fetchReportSnapshot, reportCsv, downloadReport, percent } from '../utils/historyReports';
import type { ScanHistoryItem, ScanResult, Verdict, ScanType } from '../types';

const SCAN_TYPE_LABELS: Record<ScanType, string> = {
  text: 'scanner.text.title',
  url: 'scanner.url.title',
  image: 'scanner.image.title',
  qr: 'scanner.qr.title',
};

export function History() {
  const { t } = useLanguage();
  const [searchParams] = useSearchParams();
  const [history, setHistory] = useState<ScanHistoryItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [totalItems, setTotalItems] = useState(0);
  const [filters, setFilters] = useState(() => {
    const verdictParam = (searchParams.get('verdict') || '') as Verdict | '';
    const scanTypeParam = (searchParams.get('scan_type') || '') as ScanType | '';
    return {
      verdict: verdictParam,
      scan_type: scanTypeParam,
      date_from: '',
      date_to: '',
      search: searchParams.get('search') || '',
    };
  });
  const [showFilters, setShowFilters] = useState(false);
  const [selected, setSelected] = useState<ScanHistoryItem | null>(null);
  const [detail, setDetail] = useState<ScanResult | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [exporting, setExporting] = useState(false);
  const fetchVersion = useRef(0);

  useEffect(() => {
    if (!selected) return;
    let cancelled = false;
    setDetail(null); setDetailError(null); setDetailLoading(true);
    api.getHistoryDetail(selected.scan_id ?? selected.id).then(res => {
      if (!cancelled) {
        if (res.scan_id !== (selected.scan_id ?? selected.id) || res.scan_type !== selected.scan_type ||
            !['safe','suspicious','high_risk'].includes(res.verdict)) {
          setDetailError(t('historyReport.invalidDetail'));
        } else setDetail(res);
      }
    }).catch(err => { if (!cancelled) setDetailError(err instanceof Error ? err.message : t('common.error')); })
      .finally(() => { if (!cancelled) setDetailLoading(false); });
    return () => { cancelled = true; };
  }, [selected, t]);

  const fetchHistory = useCallback(async () => {
    const version = ++fetchVersion.current;
    setLoading(true);
    setError(null);
    try {
      const params: { page?: number; page_size?: number; verdict?: Verdict; scan_type?: ScanType; start_date?: string; end_date?: string; search?: string } = {
        page,
        page_size: 20,
      };
      if (filters.verdict) params.verdict = filters.verdict;
      if (filters.scan_type) params.scan_type = filters.scan_type;
      if (filters.date_from && filters.date_to && filters.date_from > filters.date_to) throw new Error(t('historyReport.dateRangeError'));
      if (filters.date_from) params.start_date = dayBoundary(filters.date_from);
      if (filters.date_to) params.end_date = dayBoundary(filters.date_to, true);
      if (filters.search) params.search = filters.search;

      const res = await api.getHistory(params);
      if (version !== fetchVersion.current) return;
      setHistory(res.items);
      setTotalPages(res.total_pages);
      setTotalItems(res.total);
    } catch (err) {
      if (version === fetchVersion.current) { setHistory([]); setTotalPages(0); setTotalItems(0); setError(err instanceof Error ? err.message : t('common.error')); }
    } finally {
      if (version === fetchVersion.current) setLoading(false);
    }
  }, [page, filters, t]);

  useEffect(() => {
    const verdictParam = (searchParams.get('verdict') || '') as Verdict | '';
    const scanTypeParam = (searchParams.get('scan_type') || '') as ScanType | '';
    setFilters(prev => {
      if (prev.verdict === verdictParam && prev.scan_type === scanTypeParam && prev.search === (searchParams.get('search') || '')) {
        return prev;
      }
      setPage(1);
      return {
        ...prev,
        verdict: verdictParam,
        scan_type: scanTypeParam,
        search: searchParams.get('search') || '',
      };
    });
  }, [searchParams]);

  useEffect(() => {
    fetchHistory();
  }, [fetchHistory]);

  const handleExport = async () => {
    if (exporting) return;
    setExporting(true); setError(null);
    try {
      if (filters.date_from && filters.date_to && filters.date_from > filters.date_to) throw new Error(t('historyReport.dateRangeError'));
      const snapshot = await fetchReportSnapshot(params => api.getHistory(params), {
        verdict: filters.verdict || undefined, scan_type: filters.scan_type || undefined,
        start_date: filters.date_from ? dayBoundary(filters.date_from) : undefined,
        end_date: filters.date_to ? dayBoundary(filters.date_to, true) : undefined,
        search: filters.search || undefined,
      });
      downloadReport(reportCsv(snapshot), 'CyberShield_History', 'csv');
    } catch (err) { setError(err instanceof Error ? err.message : t('common.error')); }
    finally { setExporting(false); }
  };

  const handleFilterChange = (key: keyof typeof filters, value: string) => {
    setFilters(prev => ({ ...prev, [key]: value }));
    setPage(1);
  };

  const clearFilters = () => {
    setFilters({
      verdict: '',
      scan_type: '',
      date_from: '',
      date_to: '',
      search: '',
    });
    setPage(1);
  };

  const hasActiveFilters = Object.values(filters).some(v => v !== '');

  const formatDate = (dateStr: string) => {
    const date = new Date(dateStr);
    return date.toLocaleDateString(undefined, {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  };

  const getInputSnippet = (item: ScanHistoryItem) => {
    const txt = item.input_data?.text ?? item.input_preview;
    const url = item.input_data?.url ?? (item.scan_type === 'url' ? item.input_preview : undefined);
    if (item.scan_type === 'text' && txt) {
      return txt.length > 60 ? txt.slice(0, 60) + '…' : txt;
    }
    if (item.scan_type === 'url' && url) {
      return url.length > 60 ? url.slice(0, 60) + '…' : url;
    }
    if (item.scan_type === 'image' && txt) {
      return txt;
    }
    if (item.scan_type === 'qr' && txt) {
      return txt.length > 60 ? txt.slice(0, 60) + '…' : txt;
    }
    return '—';
  };

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-text">{t('nav.history')}</h1>
          <p className="text-text-secondary mt-1">{t('scanners.heroDesc')}</p>
        </div>
        <div className="flex flex-wrap gap-3">
          <Button variant="secondary" onClick={handleExport} disabled={loading || exporting || totalItems === 0}>
            <Download className="h-5 w-5 mr-2" />
            {t('action.export') || 'Export CSV'}
          </Button>
          <Button variant="ghost" onClick={() => setShowFilters(!showFilters)}>
            <Filter className="h-5 w-5 mr-2" />
            {showFilters ? (t('action.close') || 'Close') : (t('action.filters') || 'Filters')}
            {hasActiveFilters && <span className="ml-2 h-2 w-2 rounded-full bg-primary" />}
          </Button>
        </div>
      </div>

      {/* Filters */}
      {showFilters && (
        <Card className="p-4 animate-fade-in">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-4">
            <Input
              label={t('action.search') || 'Search'}
              placeholder={t('action.search') || 'Search…'}
              value={filters.search}
              onChange={(e) => handleFilterChange('search', e.target.value)}
              leftIcon={<Search className="h-4 w-4" />}
            />
            <div>
              <label className="block text-sm font-medium text-text mb-1">{t('scanner.text.modelPrediction') || 'Verdict'}</label>
              <select
                value={filters.verdict}
                onChange={(e) => handleFilterChange('verdict', e.target.value as Verdict)}
                className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent"
              >
                <option value="">{t('action.all') || 'All Verdicts'}</option>
                <option value="safe">{t('verdict.safe')}</option>
                <option value="suspicious">{t('verdict.suspicious')}</option>
                <option value="high_risk">{t('verdict.high_risk')}</option>
              </select>
            </div>
            <div>
              <label className="block text-sm font-medium text-text mb-1">{t('scanners.heroTitle') || 'Scan Type'}</label>
              <select
                value={filters.scan_type}
                onChange={(e) => handleFilterChange('scan_type', e.target.value as ScanType)}
                className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent"
              >
                <option value="">{t('action.all') || 'All Types'}</option>
                <option value="text">{t('scanner.text.title')}</option>
                <option value="url">{t('scanner.url.title')}</option>
                <option value="image">{t('scanner.image.title')}</option>
                <option value="qr">{t('scanner.qr.title')}</option>
              </select>
            </div>
            <div>
              <label className="block text-sm font-medium text-text mb-1">{t('action.from') || 'From Date'}</label>
              <input
                type="date"
                value={filters.date_from}
                onChange={(e) => handleFilterChange('date_from', e.target.value)}
                className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-text mb-1">{t('action.to') || 'To Date'}</label>
              <input
                type="date"
                value={filters.date_to}
                onChange={(e) => handleFilterChange('date_to', e.target.value)}
                className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent"
              />
            </div>
            <div className="flex items-end">
              {hasActiveFilters && (
                <Button variant="ghost" onClick={clearFilters} className="w-full">
                  <X className="h-5 w-5 mr-2" />
                  {t('action.clear') || 'Clear'}
                </Button>
              )}
            </div>
          </div>
        </Card>
      )}

      {error && <Card className="p-4 border-danger/50"><p role="alert" className="text-danger">{error}</p></Card>}
      {/* History Table */}
      <Card className="overflow-hidden">
        {loading && history.length === 0 ? (
          <div className="flex items-center justify-center py-12">
            <Loader2 className="h-8 w-8 animate-spin text-primary" />
          </div>
        ) : history.length === 0 ? (
          <div className="text-center py-12">
            <Calendar className="h-12 w-12 mx-auto text-text-muted mb-4" strokeWidth={1.5} />
            <h3 className="text-text font-medium mb-2">{t('common.noHistory') || 'No scan history found'}</h3>
            <p className="text-text-secondary">{t('common.noHistoryDesc') || 'Start scanning to see your history here'}</p>
          </div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr className="border-b border-border bg-card">
                    <th className="px-4 py-3 text-left text-xs font-semibold text-text-secondary uppercase tracking-wider">
                      {t('common.date') || 'Date'}
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-semibold text-text-secondary uppercase tracking-wider">
                      {t('scanners.heroTitle') || 'Type'}
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-semibold text-text-secondary uppercase tracking-wider">
                      {t('action.input') || 'Input'}
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-semibold text-text-secondary uppercase tracking-wider">
                      {t('scanner.text.modelPrediction') || 'Verdict'}
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-semibold text-text-secondary uppercase tracking-wider">
                      {t('scanner.text.confidence') || 'Confidence'}
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-semibold text-text-secondary uppercase tracking-wider">
                      {t('scanner.text.riskScore') || 'Risk Score'}
                    </th>
                    <th className="px-4 py-3 text-right text-xs font-semibold text-text-secondary uppercase tracking-wider">
                      {t('action.actions') || 'Actions'}
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {history.map((item) => (
                    <tr key={item.scan_id ?? item.id} className="hover:bg-card/50 transition-colors">
                      <td className="px-4 py-4 text-sm text-text-secondary whitespace-nowrap">
                        {formatDate(item.created_at)}
                      </td>
                      <td className="px-4 py-4 text-sm text-text">
                        <span className="inline-flex items-center gap-1 px-2 py-1 text-xs bg-border rounded-full">
                          {t(SCAN_TYPE_LABELS[item.scan_type])}
                        </span>
                      </td>
                      <td className="px-4 py-4 text-sm text-text-secondary max-w-xs truncate" title={getInputSnippet(item)}>
                        {getInputSnippet(item)}
                      </td>
                      <td className="px-4 py-4">
                        <RiskBadge verdict={item.verdict} />
                      </td>
                      <td className="px-4 py-4 text-sm font-mono text-text">
                        {percent(item.confidence ?? item.result?.confidence)}
                      </td>
                      <td className="px-4 py-4 text-sm font-mono text-text">
                        {percent(item.risk_score)}
                      </td>
                      <td className="px-4 py-4 text-right">
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => { setDetail(null); setDetailError(null); setDetailLoading(true); setSelected(item); }}
                        >
                          <span className="text-primary font-semibold">{t('action.viewDetails')}</span>
                        </Button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Pagination */}
            {totalPages > 1 && (
              <div className="flex items-center justify-between px-4 py-4 border-t border-border">
                <div className="text-sm text-text-secondary">
                  {t('common.showing') || 'Showing'} {((page - 1) * 20) + 1} {t('common.to') || 'to'} {Math.min(page * 20, totalItems)} {t('common.of') || 'of'} {totalItems} {t('common.results') || 'results'}
                </div>
                <div className="flex items-center gap-2">
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => setPage(p => Math.max(1, p - 1))}
                    disabled={page === 1}
                  >
                    <ChevronLeft className="h-4 w-4" />
                  </Button>
                  <span className="text-sm text-text-secondary px-3">
                    {page} / {totalPages}
                  </span>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => setPage(p => Math.min(totalPages, p + 1))}
                    disabled={page === totalPages}
                  >
                    <ChevronRight className="h-4 w-4" />
                  </Button>
                </div>
              </div>
            )}


          </>
        )}
      </Card>
      <Modal isOpen={selected !== null} onClose={() => setSelected(null)} title={t('historyReport.detailTitle')} size="lg">
        {selected && <div className="space-y-4">
          <div className="flex flex-wrap justify-between gap-2 text-text-secondary text-sm">
            <span>{t(SCAN_TYPE_LABELS[selected.scan_type])}</span><span>{formatDate(selected.created_at)}</span>
          </div>
          {detailLoading && <Loader2 className="h-6 w-6 animate-spin mx-auto text-primary" />}
          {detailError && <p role="alert" className="text-danger">{detailError}</p>}
          {detail && <>
            <div className="rounded-xl border border-border p-4 flex flex-wrap justify-between gap-4">
              <div><p className="text-sm text-text-secondary">{t('scanner.authoritativeVerdict')}</p><RiskBadge verdict={detail.verdict}/></div>
              <div><p className="text-sm text-text-secondary">{t('scanner.riskScore')}</p><p className="text-xl font-bold text-text">{percent(detail.risk_score)}</p></div>
              <div><p className="text-sm text-text-secondary">{t('historyReport.recordedConfidence')}</p><p className="text-xl font-bold text-text">{percent(detail.confidence)}</p></div>
            </div>
            {!detail.history_details_saved && <p className="rounded-lg border border-warning/40 bg-warning/10 p-3 text-sm text-text-secondary">{t('historyReport.legacyNote')}</p>}
            {detail.scan_type === 'qr' && <div className="space-y-2">
              <h3 className="font-semibold text-text">{t('scanner.qr.content.heading')}</h3>
              {getQrContentRows(detail.qr_codes?.length === 1 && detail.extracted_text ?
                {...detail, qr_codes: [{...detail.qr_codes[0], payload: detail.extracted_text, indicators: detail.indicators ?? []}]} :
                !detail.qr_codes?.length && detail.extracted_text?.includes(' | ') ?
                  {...detail, extracted_text: undefined} : detail).map((row, i) =>
                <div key={i} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border p-3">
                  <span className="rounded-lg bg-[#F47721] px-3 py-1.5 font-bold text-[#101010]">{t('scanner.qr.content.' + row.kind)}</span>
                  <span className="text-sm text-text">{row.verdict === 'unknown' ? t('scanner.notAvailable') : t('verdict.' + row.verdict)}</span>
                  {row.cue !== 'none' && <p className="w-full text-warning text-sm">{t('scanner.qr.content.' + row.cue)}</p>}
                </div>
              )}
            </div>}
            <ClassificationPanel result={detail} scanType={detail.scan_type}/>
            <SafetyRecommendations verdict={detail.verdict} scanType={detail.scan_type} recommendedActions={detail.recommended_actions}/>
            <p className="text-xs text-text-muted">{t('historyReport.historicalNote')}</p>
          </>}
        </div>}
      </Modal>
    </div>
  );
}
