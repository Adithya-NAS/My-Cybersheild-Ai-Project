/**
 * Cyber Shield AI — Reports Page.
 * Report generation with PDF/CSV export and scheduled reports.
 */
import { useState, useEffect, useCallback, useRef } from 'react';
import {
  FileText, Download, Clock, Trash2, Edit, Send, Plus,
  Loader2, AlertCircle, CheckCircle, XCircle,
} from 'lucide-react';
import { useLanguage } from '../context/LanguageContext';
import { Card } from '../components/ui';
import { Button } from '../components/ui';
import { Input } from '../components/ui';
import { Modal } from '../components/ui';
import { Tabs, TabsList, TabsTrigger, TabsContent } from '../components/ui/Tabs';
import type { Verdict, ScanType } from '../types';
import { api } from '../services/api';
import { dayBoundary, fetchReportSnapshot, reportCsv, reportPdf, downloadReport, summary, percent, type ReportSnapshot } from '../utils/historyReports';

interface Report {
  id: string;
  name: string;
  type: 'pdf' | 'csv';
  scope: 'all' | 'filtered' | 'date_range';
  filters: {
    verdict?: Verdict;
    scan_type?: ScanType;
    date_from?: string;
    date_to?: string;
  };
  schedule?: {
    frequency: 'daily' | 'weekly' | 'monthly';
    time: string;
    recipients: string[];
  };
  created_at: string;
  last_generated?: string;
  status: 'pending' | 'ready' | 'failed';
  file_size?: number;
  snapshot?: ReportSnapshot;
}

export function Reports() {
  const { t } = useLanguage();
  const [reports, setReports] = useState<Report[]>([]);
  const revision = useRef<number | null>(null);
  const saving = useRef(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<'generated' | 'scheduled'>('generated');
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [editingReport, setEditingReport] = useState<Report | null>(null);
  const [generatingReport, setGeneratingReport] = useState<string | null>(null);

  // Form state
  const [formData, setFormData] = useState({
    name: '',
    type: 'pdf' as 'pdf' | 'csv',
    scope: 'all' as 'all' | 'filtered' | 'date_range',
    verdict: '' as Verdict | '',
    scan_type: '' as ScanType | '',
    date_from: '',
    date_to: '',
    frequency: 'weekly' as 'daily' | 'weekly' | 'monthly',
    time: '09:00',
    recipients: '',
  });

  const loadReports = useCallback(async () => {
    setLoading(true);
    try {
      const stored = await api.getAccountReports<Report>();
      revision.current = stored.revision;
      setReports(stored.reports.map(r => !r.schedule && (!r.snapshot || r.snapshot.version !== 1 || !Array.isArray(r.snapshot.rows))
        ? {...r, status: 'pending' as const, file_size: undefined, last_generated: undefined, snapshot: undefined} : r));
    } catch (err) {
      setError(err instanceof Error ? err.message : t('common.error'));
    } finally {
      setLoading(false);
    }
  }, [t]);

  const saveReports = useCallback(async (newReports: Report[]) => {
    if (saving.current || revision.current == null) throw new Error(t('common.error'));
    saving.current = true;
    try {
      const saved = await api.saveAccountReports(revision.current, newReports);
      revision.current = saved.revision;
      setReports(newReports);
    } finally { saving.current = false; }
  }, [t]);

  useEffect(() => {
    loadReports();
  }, [loadReports]);

  const handleGenerateReport = async (report: Report) => {
    if (generatingReport || report.schedule) return;
    setGeneratingReport(report.id); setError(null);
    try {
      const f = report.filters;
      if (report.scope === 'date_range' && f.date_from && f.date_to && f.date_from > f.date_to)
        throw new Error(t('historyReport.dateRangeError'));
      const snapshot = await fetchReportSnapshot(params => api.getHistory(params), report.scope === 'all' ? {} : {
        verdict: f.verdict, scan_type: f.scan_type,
        start_date: report.scope === 'date_range' && f.date_from ? dayBoundary(f.date_from) : undefined,
        end_date: report.scope === 'date_range' && f.date_to ? dayBoundary(f.date_to, true) : undefined,
      });
      const content = report.type === 'csv' ? reportCsv(snapshot) : reportPdf(report.name, snapshot);
      const updated: Report = { ...report, status: 'ready', snapshot,
        last_generated: snapshot.generatedAt, file_size: new Blob([content]).size };
      await saveReports(reports.map(r => r.id === report.id ? updated : r));
    } catch (err) {
      setError(err instanceof Error ? err.message : t('common.error'));
      // Never mark a report ready if fetch or local persistence fails.
    } finally { setGeneratingReport(null); }
  };

  const handleDownloadReport = (report: Report) => {
    if (!report.snapshot || report.status !== 'ready') return;
    try {
      const snapshot = report.snapshot;
      const content = report.type === 'csv' ? reportCsv(snapshot) : reportPdf(report.name, snapshot);
      downloadReport(content, report.name, report.type);
    } catch (err) { setError(err instanceof Error ? err.message : t('common.error')); }
  };

  const handleCreateReport = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (generatingReport) return;
    if (formData.scope === 'date_range' && formData.date_from && formData.date_to && formData.date_from > formData.date_to) {
      setError(t('historyReport.dateRangeError')); return;
    }
    const newReport: Report = {
      id: editingReport?.id ?? `report-${crypto.randomUUID()}`,
      name: formData.name,
      type: formData.type,
      scope: formData.scope,
      filters: {
        verdict: formData.verdict || undefined,
        scan_type: formData.scan_type || undefined,
        date_from: formData.date_from || undefined,
        date_to: formData.date_to || undefined,
      },
      created_at: editingReport?.created_at ?? new Date().toISOString(),
      status: 'pending',
    };
    try {
      await saveReports(editingReport ? reports.map(r => r.id === editingReport.id ? newReport : r) : [newReport, ...reports]);
      setShowCreateModal(false); resetForm();
    } catch (err) { setError(err instanceof Error ? err.message : t('common.error')); }
  };

  const handleCreateScheduledReport = (e: React.FormEvent) => {
    e.preventDefault(); setError(t('historyReport.schedulerUnavailable'));
  };

  const handleDeleteReport = async (id: string) => {
    if (generatingReport) return;
    if (window.confirm(t('reports.confirmDelete') || 'Are you sure you want to delete this report?')) {
      try { await saveReports(reports.filter(r => r.id !== id)); } catch (err) { setError(err instanceof Error ? err.message : t('common.error')); }
    }
  };

  const handleEditReport = (report: Report) => {
    if (generatingReport) return;
    if (report.schedule) { setError(t('historyReport.schedulerUnavailable')); return; }
    setEditingReport(report);
    setFormData({
      name: report.name,
      type: report.type,
      scope: report.scope,
      verdict: report.filters.verdict || '',
      scan_type: report.filters.scan_type || '',
      date_from: report.filters.date_from || '',
      date_to: report.filters.date_to || '',
      frequency: 'weekly',
      time: '09:00',
      recipients: '',
    });
    setShowCreateModal(true);
  };

  const resetForm = useCallback(() => {
    setFormData({
      name: '',
      type: 'pdf',
      scope: 'all',
      verdict: '',
      scan_type: '',
      date_from: '',
      date_to: '',
      frequency: 'weekly',
      time: '09:00',
      recipients: '',
    });
    setEditingReport(null);
  }, []);

  // Stable close handler so the Modal's focus-trap effect does not re-run on
  // every keystroke (which would steal focus back from the report name input).
  const closeCreateModal = useCallback(() => {
    setShowCreateModal(false);
    resetForm();
  }, [resetForm]);

  const openCreateModal = () => {
    resetForm();
    setShowCreateModal(true);
  };

  const openScheduleModal = () => { setError(t('historyReport.schedulerUnavailable')); };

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

  const formatFileSize = (bytes?: number) => {
    if (!bytes) return '—';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  const getStatusIcon = (status: Report['status']) => {
    switch (status) {
      case 'ready': return <CheckCircle className="h-4 w-4 text-safe" />;
      case 'pending': return <Loader2 className="h-4 w-4 animate-spin text-warning" />;
      case 'failed': return <XCircle className="h-4 w-4 text-danger" />;
    }
  };

  const filteredReports = reports.filter(r =>
    activeTab === 'generated' ? !r.schedule : !!r.schedule
  );

  if (loading) {
    return (
      <div className="flex h-[calc(100vh-3.5rem)] items-center justify-center">
        <Loader2 className="h-10 w-10 animate-spin text-primary" />
      </div>
    );
  }

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-text">{t('nav.reports')}</h1>
          <p className="text-text-secondary mt-1">{t('reports.desc') || 'Generate and manage security scan reports'}</p>
        </div>
        <div className="flex flex-wrap gap-3">
          <Button onClick={openCreateModal} disabled={generatingReport !== null}>
            <Plus className="h-5 w-5 mr-2" />
            {t('reports.createReport') || 'Create Report'}
          </Button>
          <Button variant="secondary" onClick={openScheduleModal}>
            <Clock className="h-5 w-5 mr-2" />
            {t('reports.scheduleReport') || 'Schedule Report'}
          </Button>
        </div>
      </div>

      <p className="text-sm text-text-secondary">{t('historyReport.reportNote')}</p>
      {/* Tabs */}
      <Tabs value={activeTab} onValueChange={(v) => setActiveTab(v as 'generated' | 'scheduled')} className="w-full mb-6">
        <TabsList className="w-full max-w-md mx-auto">
          <TabsTrigger value="generated">
            <span className="flex items-center justify-center gap-2">
              <FileText className="h-4 w-4" />
              {t('reports.generated') || 'Generated Reports'}
            </span>
          </TabsTrigger>
          <TabsTrigger value="scheduled">
            <span className="flex items-center justify-center gap-2">
              <Clock className="h-4 w-4" />
              {t('reports.scheduled') || 'Scheduled Reports'}
            </span>
          </TabsTrigger>
        </TabsList>

        {/* Generated Reports */}
        <TabsContent value="generated" className="animate-fade-in">
          {filteredReports.length === 0 ? (
            <Card className="p-12 text-center">
              <FileText className="h-16 w-16 mx-auto text-text-muted mb-4" strokeWidth={1.5} />
              <h3 className="text-text font-medium mb-2">{t('reports.noReports') || 'No reports generated yet'}</h3>
              <p className="text-text-secondary mb-6">{t('reports.noReportsDesc') || 'Create your first report to see it here'}</p>
              <Button onClick={openCreateModal} disabled={generatingReport !== null}>
                <Plus className="h-5 w-5 mr-2" />
                {t('reports.createReport') || 'Create Report'}
              </Button>
            </Card>
          ) : (
            <div className="space-y-4">
              {filteredReports.map(report => (
                <ReportCard
                  key={report.id}
                  report={report}
                  onGenerate={() => handleGenerateReport(report)}
                  onDownload={() => handleDownloadReport(report)}
                  onEdit={() => handleEditReport(report)}
                  onDelete={() => handleDeleteReport(report.id)}
                  generating={generatingReport === report.id}
                  t={t}
                  formatDate={formatDate}
                  formatFileSize={formatFileSize}
                  getStatusIcon={getStatusIcon}
                />
              ))}
            </div>
          )}
        </TabsContent>

        {/* Scheduled Reports */}
        <TabsContent value="scheduled" className="animate-fade-in">
          <p className="text-sm text-warning mb-4">{t('historyReport.schedulerUnavailable')}</p>
          {filteredReports.length === 0 ? (
            <Card className="p-12 text-center">
              <Clock className="h-16 w-16 mx-auto text-text-muted mb-4" strokeWidth={1.5} />
              <h3 className="text-text font-medium mb-2">{t('reports.noScheduled') || 'No scheduled reports'}</h3>
              <p className="text-text-secondary mb-6">{t('reports.noScheduledDesc') || 'Schedule automated report delivery'}</p>
              <Button variant="secondary" onClick={openScheduleModal}>
                <Plus className="h-5 w-5 mr-2" />
                {t('reports.scheduleReport') || 'Schedule Report'}
              </Button>
            </Card>
          ) : (
            <div className="space-y-4">
              {filteredReports.map(report => (
                <ScheduledReportCard
                  key={report.id}
                  report={report}
                  onEdit={() => handleEditReport(report)}
                  onDelete={() => handleDeleteReport(report.id)}
                  t={t}
                  formatDate={formatDate}
                />
              ))}
            </div>
          )}
        </TabsContent>
      </Tabs>

      {error && (
        <Card className="p-4 border-danger/50">
          <p className="text-danger flex items-center gap-2">
            <AlertCircle className="h-5 w-5" />
            {error}
          </p>
        </Card>
      )}

      {/* Create Report Modal */}
      <Modal
        isOpen={showCreateModal}
        onClose={closeCreateModal}
        title={editingReport ? (t('reports.editReport') || 'Edit Report') : (t('reports.createReport') || 'Create Report')}
        size="lg"
      >
        <form onSubmit={editingReport?.schedule ? handleCreateScheduledReport : handleCreateReport} className="space-y-4">
          <Input
            label={t('reports.name') || 'Report Name'}
            placeholder={t('reports.namePlaceholder') || 'e.g., Weekly Security Summary'}
            value={formData.name}
            onChange={(e) => setFormData(prev => ({ ...prev, name: e.target.value }))}
            required
          />

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-sm font-medium text-text mb-1">{t('reports.type') || 'Report Type'}</label>
              <select
                value={formData.type}
                onChange={(e) => setFormData(prev => ({ ...prev, type: e.target.value as 'pdf' | 'csv' }))}
                className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent"
              >
                <option value="pdf">{t('reports.pdf') || 'PDF Report'}</option>
                <option value="csv">{t('reports.csv') || 'CSV Export'}</option>
              </select>
            </div>
            <div>
              <label className="block text-sm font-medium text-text mb-1">{t('reports.scope') || 'Scope'}</label>
              <select
                value={formData.scope}
                onChange={(e) => setFormData(prev => ({ ...prev, scope: e.target.value as 'all' | 'filtered' | 'date_range' }))}
                className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent"
              >
                <option value="all">{t('reports.allScans') || 'All Scans'}</option>
                <option value="filtered">{t('reports.filteredScans') || 'Filtered Scans'}</option>
                <option value="date_range">{t('reports.dateRange') || 'Date Range'}</option>
              </select>
            </div>
          </div>

          {(formData.scope === 'filtered' || formData.scope === 'date_range') && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label className="block text-sm font-medium text-text mb-1">{t('scanner.text.modelPrediction') || 'Verdict'}</label>
                <select
                  value={formData.verdict}
                  onChange={(e) => setFormData(prev => ({ ...prev, verdict: e.target.value as Verdict }))}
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
                  value={formData.scan_type}
                  onChange={(e) => setFormData(prev => ({ ...prev, scan_type: e.target.value as ScanType }))}
                  className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent"
                >
                  <option value="">{t('action.all') || 'All Types'}</option>
                  <option value="text">{t('scanner.text.title')}</option>
                  <option value="url">{t('scanner.url.title')}</option>
                  <option value="image">{t('scanner.image.title')}</option>
                  <option value="qr">{t('scanner.qr.title')}</option>
                </select>
              </div>
            </div>
          )}

          {formData.scope === 'date_range' && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <Input
                label={t('action.from') || 'From Date'}
                type="date"
                value={formData.date_from}
                onChange={(e) => setFormData(prev => ({ ...prev, date_from: e.target.value }))}
              />
              <Input
                label={t('action.to') || 'To Date'}
                type="date"
                value={formData.date_to}
                onChange={(e) => setFormData(prev => ({ ...prev, date_to: e.target.value }))}
              />
            </div>
          )}

          {editingReport?.schedule && (
            <div className="pt-4 border-t border-border">
              <h4 className="font-medium text-text mb-4">{t('reports.scheduleSettings') || 'Schedule Settings'}</h4>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <div>
                  <label className="block text-sm font-medium text-text mb-1">{t('reports.frequency') || 'Frequency'}</label>
                  <select
                    value={formData.frequency}
                    onChange={(e) => setFormData(prev => ({ ...prev, frequency: e.target.value as 'daily' | 'weekly' | 'monthly' }))}
                    className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent"
                  >
                    <option value="daily">{t('reports.daily') || 'Daily'}</option>
                    <option value="weekly">{t('reports.weekly') || 'Weekly'}</option>
                    <option value="monthly">{t('reports.monthly') || 'Monthly'}</option>
                  </select>
                </div>
                <div>
                  <label className="block text-sm font-medium text-text mb-1">{t('reports.time') || 'Time'}</label>
                  <input
                    type="time"
                    value={formData.time}
                    onChange={(e) => setFormData(prev => ({ ...prev, time: e.target.value }))}
                    className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent"
                  />
                </div>
                <div className="sm:col-span-3">
                  <label className="block text-sm font-medium text-text mb-1">{t('reports.recipients') || 'Recipients (comma-separated emails)'}</label>
                  <input
                    type="text"
                    value={formData.recipients}
                    onChange={(e) => setFormData(prev => ({ ...prev, recipients: e.target.value }))}
                    placeholder="security@company.com, admin@company.com"
                    className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent"
                  />
                </div>
              </div>
            </div>
          )}

          <div className="flex justify-end gap-3 pt-4 border-t border-border">
            <Button type="button" variant="secondary" onClick={() => { setShowCreateModal(false); resetForm(); }}>
              {t('action.cancel') || 'Cancel'}
            </Button>
            <Button type="submit" disabled={!formData.name.trim() || generatingReport !== null}>
              {editingReport ? (t('action.save') || 'Save') : (t('reports.createReport') || 'Create Report')}
            </Button>
          </div>
        </form>
      </Modal>
    </div>
  );
}

function ReportCard({
  report,
  onGenerate,
  onDownload,
  onEdit,
  onDelete,
  generating,
  t,
  formatDate,
  formatFileSize,
  getStatusIcon,
}: {
  report: Report;
  onGenerate: () => void;
  onDownload: () => void;
  onEdit: () => void;
  onDelete: () => void;
  generating: boolean;
  t: (key: string) => string;
  formatDate: (date: string) => string;
  formatFileSize: (bytes?: number) => string;
  getStatusIcon: (status: Report['status']) => React.ReactNode;
}) {
  return (
    <Card className="p-4">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div className="flex items-center gap-4">
          <div className="p-3 rounded-xl bg-primary/10 text-primary">
            <FileText className="h-6 w-6" />
          </div>
          <div>
            <h3 className="font-semibold text-text">{report.name}</h3>
            <div className="flex items-center gap-3 text-sm text-text-secondary mt-1">
              <span className="flex items-center gap-1">
                {report.type.toUpperCase()}
              </span>
              <span>•</span>
              <span>{formatDate(report.created_at)}</span>
              <span>•</span>
              <span>{formatFileSize(report.file_size)}</span>
            </div>
            {report.snapshot && (() => {
              const m = summary(report.snapshot);
              return <div className="mt-2 flex flex-wrap gap-3 text-xs text-text-secondary">
                <span>{t('historyReport.total')}: <b>{m.total}</b></span>
                <span className="text-safe">{t('verdict.safe')}: {m.safe}</span>
                <span className="text-warning">{t('verdict.suspicious')}: {m.suspicious}</span>
                <span className="text-danger">{t('verdict.high_risk')}: {m.high}</span>
                <span>{t('historyReport.averageRisk')}: {percent(m.averageRisk)}</span>
              </div>;
            })()}
          </div>
        </div>
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 px-3 py-1 rounded-full bg-card border border-border">
            {getStatusIcon(report.status)}
            <span className="text-sm font-medium text-text-secondary capitalize">{t('historyReport.' + report.status)}</span>
          </div>
          {report.status !== 'ready' && !generating && (
            <Button size="sm" onClick={onGenerate}>
              <Loader2 className="h-4 w-4 mr-1" />
              {t('reports.generate') || 'Generate'}
            </Button>
          )}
          {generating && (
            <Button size="sm" disabled>
              <Loader2 className="h-4 w-4 animate-spin mr-1" />
              {t('common.scanning') || 'Generating...'}
            </Button>
          )}
          {report.status === 'ready' && (
            <Button size="sm" variant="secondary" onClick={onDownload}>
              <Download className="h-4 w-4 mr-1" />
              {t('action.download') || 'Download'}
            </Button>
          )}
          <Button variant="ghost" size="sm" onClick={onEdit}>
            <Edit className="h-4 w-4" />
          </Button>
          <Button variant="ghost" size="sm" onClick={onDelete} className="text-danger">
            <Trash2 className="h-4 w-4" />
          </Button>
        </div>
      </div>
    </Card>
  );
}

function ScheduledReportCard({
  report,
  onEdit,
  onDelete,
  formatDate,
}: {
  report: Report;
  onEdit: () => void;
  onDelete: () => void;
  t: (key: string) => string;
  formatDate: (date: string) => string;
}) {
  const schedule = report.schedule!;
  return (
    <Card className="p-4">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div className="flex items-center gap-4">
          <div className="p-3 rounded-xl bg-primary/10 text-primary">
            <Clock className="h-6 w-6" />
          </div>
          <div>
            <h3 className="font-semibold text-text">{report.name}</h3>
            <div className="flex items-center gap-3 text-sm text-text-secondary mt-1">
              <span className="flex items-center gap-1">
                <Send className="h-3.5 w-3.5" />
                {schedule.frequency.charAt(0).toUpperCase() + schedule.frequency.slice(1)}
              </span>
              <span>•</span>
              <span className="flex items-center gap-1">
                <Clock className="h-3.5 w-3.5" />
                {schedule.time}
              </span>
              <span>•</span>
              <span>{formatDate(report.created_at)}</span>
            </div>
            {schedule.recipients.length > 0 && (
              <p className="text-xs text-text-muted mt-1 flex items-center gap-1">
                <Send className="h-3 w-3" />
                {schedule.recipients.join(', ')}
              </p>
            )}
          </div>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="ghost" size="sm" onClick={onEdit}>
            <Edit className="h-4 w-4" />
          </Button>
          <Button variant="ghost" size="sm" onClick={onDelete} className="text-danger">
            <Trash2 className="h-4 w-4" />
          </Button>
        </div>
      </div>
    </Card>
  );
}
