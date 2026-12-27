/**
 * Cyber Shield AI â€” Analytics Page.
 * Visualizations for threat trends, verdict distribution, and scan volume.
 */
import { useState, useEffect } from 'react';
import {
  Line, Area, BarChart, Bar, PieChart, Pie, Cell,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend,
  ComposedChart,
} from 'recharts';
import { Loader2, TrendingUp, TrendingDown, Minus, Calendar, Download, AlertCircle, AlertTriangle, XCircle, Shield } from 'lucide-react';
import { useLanguage } from '../context/LanguageContext';
import { api } from '../services/api';
import { Card } from '../components/ui';
import { Button } from '../components/ui';
import { SemiCircularGauge } from '../components/ui';
import { Tabs, TabsList, TabsTrigger, TabsContent } from '../components/ui/Tabs';
import type { StatsOverview, HealthStatus } from '../types';

interface TimeSeriesData {
  date: string;
  scans: number;
  safe: number;
  suspicious: number;
  high_risk: number;
}

interface VerdictDistribution {
  verdict: string;
  count: number;
  fill: string;
}

interface ScanTypeDistribution {
  type: string;
  count: number;
  fill: string;
}

const VERDICT_COLORS = {
  safe: 'var(--color-safe)',
  suspicious: 'var(--color-warning)',
  high_risk: 'var(--color-danger)',
};

const SCAN_TYPE_COLORS = {
  text: 'var(--color-primary)',
  url: 'var(--color-info)',
  image: 'var(--color-primary-secondary)',
  qr: 'var(--color-warning)',
};

export function Analytics() {
  const { t } = useLanguage();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [stats, setStats] = useState<StatsOverview | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [timeSeries, setTimeSeries] = useState<TimeSeriesData[]>([]);
  const [verdictDist, setVerdictDist] = useState<VerdictDistribution[]>([]);
  const [scanTypeDist, setScanTypeDist] = useState<ScanTypeDistribution[]>([]);
  const [dateRange, setDateRange] = useState<'7d' | '30d' | '90d' | 'all'>('30d');

  const fetchAnalytics = async () => {
    setLoading(true);
    setError(null);
    try {
      // Backend caps page_size at 100 (history.py: Query(20, ge=1, le=100));
      // requesting 1000 returns 422. Page through all records for the
      // selected range (100 per request) so charts reflect the full DB set,
      // not just the first page.
      const PAGE_SIZE = 100;
      const startDate = getDateFrom(dateRange);
      const [statsRes, firstPage, healthRes] = await Promise.all([
        api.getStatsOverview(),
        api.getHistory({ page: 1, page_size: PAGE_SIZE, start_date: startDate }),
        api.healthCheck(),
      ]);
      const allItems = [...firstPage.items];
      const totalPages = firstPage.total_pages || 1;
      for (let page = 2; page <= totalPages; page++) {
        const next = await api.getHistory({ page, page_size: PAGE_SIZE, start_date: startDate });
        allItems.push(...next.items);
      }
      setStats(statsRes);
      setHealth(healthRes);
      processHistoryData(allItems);
    } catch (err) {
      setError(err instanceof Error ? err.message : t('common.error'));
    } finally {
      setLoading(false);
    }
  };

  const getDateFrom = (range: string) => {
    const now = new Date();
    const days = range === '7d' ? 7 : range === '30d' ? 30 : range === '90d' ? 90 : 3650;
    const date = new Date(now.getTime() - days * 24 * 60 * 60 * 1000);
    return date.toISOString().split('T')[0];
  };

  const processHistoryData = (items: any[]) => {
    // Time series data (group by day)
    const dayMap = new Map<string, TimeSeriesData>();
    items.forEach(item => {
      const day = item.created_at.split('T')[0];
      if (!dayMap.has(day)) {
        dayMap.set(day, { date: day, scans: 0, safe: 0, suspicious: 0, high_risk: 0 });
      }
      const entry = dayMap.get(day)!;
      entry.scans++;
      if (item.verdict === 'safe') entry.safe++;
      else if (item.verdict === 'suspicious') entry.suspicious++;
      else if (item.verdict === 'high_risk') entry.high_risk++;
    });
    const sortedDays = Array.from(dayMap.values()).sort((a, b) => a.date.localeCompare(b.date));
    setTimeSeries(sortedDays);

    // Verdict distribution â€” guard against unexpected values (undefined
    // would previously increment NaN).
    const verdictCounts = { safe: 0, suspicious: 0, high_risk: 0 };
    items.forEach(item => {
      if (item.verdict in verdictCounts) verdictCounts[item.verdict as keyof typeof verdictCounts]++;
    });
    setVerdictDist([
      { verdict: t('verdict.safe'), count: verdictCounts.safe, fill: VERDICT_COLORS.safe },
      { verdict: t('verdict.suspicious'), count: verdictCounts.suspicious, fill: VERDICT_COLORS.suspicious },
      { verdict: t('verdict.high_risk'), count: verdictCounts.high_risk, fill: VERDICT_COLORS.high_risk },
    ]);

    // Scan type distribution
    const typeCounts = { text: 0, url: 0, image: 0, qr: 0 };
    items.forEach(item => {
      if (item.scan_type in typeCounts) typeCounts[item.scan_type as keyof typeof typeCounts]++;
    });
    setScanTypeDist([
      { type: t('scanner.text.title'), count: typeCounts.text, fill: SCAN_TYPE_COLORS.text },
      { type: t('scanner.url.title'), count: typeCounts.url, fill: SCAN_TYPE_COLORS.url },
      { type: t('scanner.image.title'), count: typeCounts.image, fill: SCAN_TYPE_COLORS.image },
      { type: t('scanner.qr.title'), count: typeCounts.qr, fill: SCAN_TYPE_COLORS.qr },
    ]);
  };

  useEffect(() => {
    fetchAnalytics();
  }, [dateRange]);

  // Calculate trends (second half vs first half of the selected period).
  // Previously this early-returned without resetting, so stale deltas from a
  // prior range were shown for single-day/empty series; always recompute.
  const [trends, setTrends] = useState<{ scans: number; safe: number; suspicious: number; high_risk: number }>({ scans: 0, safe: 0, suspicious: 0, high_risk: 0 });

  useEffect(() => {
    if (timeSeries.length < 2) {
      setTrends({ scans: 0, safe: 0, suspicious: 0, high_risk: 0 });
      return;
    }
    const mid = Math.floor(timeSeries.length / 2);
    const firstHalf = timeSeries.slice(0, mid);
    const secondHalf = timeSeries.slice(mid);
    const sum = (arr: TimeSeriesData[], key: keyof TimeSeriesData) => arr.reduce((a, b) => a + (b[key] as number), 0);
    setTrends({
      scans: sum(secondHalf, 'scans') - sum(firstHalf, 'scans'),
      safe: sum(secondHalf, 'safe') - sum(firstHalf, 'safe'),
      suspicious: sum(secondHalf, 'suspicious') - sum(firstHalf, 'suspicious'),
      high_risk: sum(secondHalf, 'high_risk') - sum(firstHalf, 'high_risk'),
    });
  }, [timeSeries]);

  // Export the currently charted daily series as CSV (real data, no handler was wired before).
  const handleExportCsv = () => {
    if (timeSeries.length === 0) return;
    const header = 'date,scans,safe,suspicious,high_risk';
    const rows = timeSeries.map((d) => `${d.date},${d.scans},${d.safe},${d.suspicious},${d.high_risk}`);
    const blob = new Blob([[header, ...rows].join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `analytics-${dateRange}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const renderCustomTooltip = ({ active, payload, label }: any) => {
    if (!active || !payload) return null;
    return (
      <div className="bg-card border border-border rounded-lg p-3 shadow-lg">
        <p className="font-medium text-text mb-2">{label}</p>
        {payload.map((entry: any, i: number) => (
          <p key={i} className="text-sm flex items-center gap-2">
            <span className="w-2 h-2 rounded-full" style={{ backgroundColor: entry.color }} />
            <span className="text-text-secondary">{entry.name}: </span>
            <span className="font-mono text-text">{entry.value}</span>
          </p>
        ))}
      </div>
    );
  };

  if (loading && !stats) {
    return (
      <div className="flex h-[calc(100vh-3.5rem)] items-center justify-center">
        <div className="flex flex-col items-center gap-4 text-center">
          <Loader2 className="h-10 w-10 animate-spin text-primary" />
          <p className="text-text-secondary">{t('common.loading')}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-text">{t('nav.analytics')}</h1>
          <p className="text-text-secondary mt-1">{t('scanners.heroDesc')}</p>
        </div>
        <div className="flex flex-wrap gap-3">
          <div className="flex items-center gap-2">
            <Calendar className="h-5 w-5 text-text-muted" />
            <select
              value={dateRange}
              onChange={(e) => setDateRange(e.target.value as any)}
              className="px-3 py-2 bg-card border border-border rounded-xl text-text focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent"
            >
              <option value="7d">{t('analytics.last7d') || 'Last 7 Days'}</option>
              <option value="30d">{t('analytics.last30d') || 'Last 30 Days'}</option>
              <option value="90d">{t('analytics.last90d') || 'Last 90 Days'}</option>
              <option value="all">{t('analytics.allTime') || 'All Time'}</option>
            </select>
          </div>
          <Button variant="secondary" disabled={timeSeries.length === 0} onClick={handleExportCsv}>
            <Download className="h-5 w-5 mr-2" />
            {t('action.export') || 'Export CSV'}
          </Button>
        </div>
      </div>

      {/* Stats Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label={t('analytics.totalScans') || 'Total Scans'}
          value={stats?.total_scans || 0}
          trend={trends.scans}
          icon={<Calendar className="h-6 w-6 text-primary" />}
        />
        <StatCard
          label={t('verdict.safe')}
          value={stats?.safe_count || 0}
          trend={trends.safe}
          color="safe"
          icon={<TrendingUp className="h-6 w-6 text-safe" />}
        />
        <StatCard
          label={t('verdict.suspicious')}
          value={stats?.suspicious_count || 0}
          trend={trends.suspicious}
          color="warning"
          icon={<AlertTriangle className="h-6 w-6 text-warning" />}
        />
        <StatCard
          label={t('verdict.high_risk')}
          value={stats?.high_risk_count || 0}
          trend={trends.high_risk}
          color="danger"
          icon={<XCircle className="h-6 w-6 text-danger" />}
        />
      </div>

      {/* System Health */}
      <Card className="p-6">
        <h3 className="font-semibold text-text mb-4 flex items-center gap-2">
          <Shield className="h-5 w-5 text-safe" />
          {t('dashboard.systemHealth') || 'System Health'}
        </h3>
        <div className="flex justify-center">
          <SemiCircularGauge
            value={
              health?.status === 'healthy' ? 100 :
              health?.status === 'degraded' ? 60 :
              health?.status === 'unhealthy' ? 20 : 0
            }
            status={health?.status}
            size={160}
          />
        </div>
      </Card>

      {/* Charts Tabs */}
      <Tabs defaultValue="trends" className="w-full">
        <TabsList className="w-full max-w-md mx-auto mb-6">
          <TabsTrigger value="trends">{t('analytics.threatTrends') || 'Threat Trends'}</TabsTrigger>
          <TabsTrigger value="distribution">{t('analytics.distribution') || 'Distribution'}</TabsTrigger>
          <TabsTrigger value="volume">{t('analytics.scanVolume') || 'Scan Volume'}</TabsTrigger>
        </TabsList>

        <TabsContent value="trends" className="animate-fade-in">
          <Card className="p-6 h-[400px]">
            <h3 className="font-semibold text-text mb-4">{t('analytics.threatTrends') || 'Threat Trends Over Time'}</h3>
            {timeSeries.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={timeSeries} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" />
                  <XAxis
                    dataKey="date"
                    tickFormatter={(date) => new Date(date).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}
                    stroke="var(--color-text-muted)"
                    fontSize={12}
                    tick={{ fill: 'var(--color-text-muted)' }}
                    axisLine={{ stroke: 'var(--color-border)' }}
                  />
                  <YAxis
                    stroke="var(--color-text-muted)"
                    fontSize={12}
                    tick={{ fill: 'var(--color-text-muted)' }}
                    axisLine={{ stroke: 'var(--color-border)' }}
                  />
                  <Tooltip content={renderCustomTooltip} />
                  <Legend />
                  <Line
                    type="monotone"
                    dataKey="scans"
                    name={t('analytics.totalScans') || 'Total Scans'}
                    stroke="var(--color-primary)"
                    strokeWidth={2}
                    dot={false}
                    activeDot={{ r: 6 }}
                  />
                  <Area
                    type="monotone"
                    dataKey="safe"
                    name={t('verdict.safe')}
                    stroke="var(--color-safe)"
                    fill="var(--color-safe)"
                    fillOpacity={0.1}
                    strokeWidth={2}
                    dot={false}
                  />
                  <Area
                    type="monotone"
                    dataKey="suspicious"
                    name={t('verdict.suspicious')}
                    stroke="var(--color-warning)"
                    fill="var(--color-warning)"
                    fillOpacity={0.1}
                    strokeWidth={2}
                    dot={false}
                  />
                  <Area
                    type="monotone"
                    dataKey="high_risk"
                    name={t('verdict.high_risk')}
                    stroke="var(--color-danger)"
                    fill="var(--color-danger)"
                    fillOpacity={0.1}
                    strokeWidth={2}
                    dot={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            ) : (
              <EmptyChart message={t('analytics.noData') || 'No data available for this period'} />
            )}
          </Card>
        </TabsContent>

        <TabsContent value="distribution" className="animate-fade-in">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card className="p-6 h-[400px]">
              <h3 className="font-semibold text-text mb-4">{t('analytics.verdictDistribution') || 'Verdict Distribution'}</h3>
              {verdictDist.some(d => d.count > 0) ? (
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={verdictDist}
                      cx="50%"
                      cy="50%"
                      innerRadius={60}
                      outerRadius={100}
                      paddingAngle={2}
                      dataKey="count"
                      nameKey="verdict"
                      label={({ verdict, percent }) => `${verdict} ${(percent * 100).toFixed(0)}%`}
                      labelLine={false}
                    >
                      {verdictDist.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.fill} />
                      ))}
                    </Pie>
                    <Tooltip content={renderCustomTooltip} />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              ) : (
                <EmptyChart message={t('analytics.noData') || 'No data available'} />
              )}
            </Card>

            <Card className="p-6 h-[400px]">
              <h3 className="font-semibold text-text mb-4">{t('analytics.scanTypeDistribution') || 'Scan Type Distribution'}</h3>
              {scanTypeDist.some(d => d.count > 0) ? (
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={scanTypeDist}
                      cx="50%"
                      cy="50%"
                      innerRadius={60}
                      outerRadius={100}
                      paddingAngle={2}
                      dataKey="count"
                      nameKey="type"
                      label={({ type, percent }) => `${type} ${(percent * 100).toFixed(0)}%`}
                      labelLine={false}
                    >
                      {scanTypeDist.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.fill} />
                      ))}
                    </Pie>
                    <Tooltip content={renderCustomTooltip} />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              ) : (
                <EmptyChart message={t('analytics.noData') || 'No data available'} />
              )}
            </Card>
          </div>
        </TabsContent>

        <TabsContent value="volume" className="animate-fade-in">
          <Card className="p-6 h-[400px]">
            <h3 className="font-semibold text-text mb-4">{t('analytics.dailyVolume') || 'Daily Scan Volume'}</h3>
            {timeSeries.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={timeSeries} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" />
                  <XAxis
                    dataKey="date"
                    tickFormatter={(date) => new Date(date).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}
                    stroke="var(--color-text-muted)"
                    fontSize={12}
                    tick={{ fill: 'var(--color-text-muted)' }}
                    axisLine={{ stroke: 'var(--color-border)' }}
                  />
                  <YAxis
                    stroke="var(--color-text-muted)"
                    fontSize={12}
                    tick={{ fill: 'var(--color-text-muted)' }}
                    axisLine={{ stroke: 'var(--color-border)' }}
                  />
                  <Tooltip content={renderCustomTooltip} />
                  <Legend />
                  <Bar dataKey="scans" name={t('analytics.totalScans') || 'Total Scans'} fill="var(--color-primary)" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <EmptyChart message={t('analytics.noData') || 'No data available for this period'} />
            )}
          </Card>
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
    </div>
  );
}

function StatCard({ label, value, trend, color = 'primary', icon }: { label: string; value: number; trend: number; color?: 'primary' | 'safe' | 'warning' | 'danger'; icon: React.ReactNode }) {
  const { t } = useLanguage();
  const trendIcon = trend > 0 ? <TrendingUp className="h-4 w-4" /> : trend < 0 ? <TrendingDown className="h-4 w-4" /> : <Minus className="h-4 w-4" />;
  const trendColor = trend > 0 ? 'text-safe' : trend < 0 ? 'text-danger' : 'text-text-muted';
  const colorClass = color === 'safe' ? 'text-safe' : color === 'warning' ? 'text-warning' : color === 'danger' ? 'text-danger' : 'text-primary';
  // Static map (was `bg-${color}/10` â€” Tailwind cannot generate dynamic
  // class names at build time, so the background never rendered).
  const bgClass =
    color === 'safe' ? 'bg-safe/10' : color === 'warning' ? 'bg-warning/10' : color === 'danger' ? 'bg-danger/10' : 'bg-primary/10';

  return (
    <Card className="p-5">
      <div className="flex items-start justify-between">
        <div>
          <p className="text-sm text-text-secondary">{label}</p>
          <p className="text-3xl font-bold text-text mt-1">{value.toLocaleString()}</p>
        </div>
        <div className={`p-3 rounded-xl ${bgClass} ${colorClass}`}>{icon}</div>
      </div>
      <div className="mt-4 flex items-center gap-2">
        <span className={`text-sm font-medium ${trendColor} flex items-center gap-1`}>
          {trendIcon}
          {trend >= 0 ? '+' : ''}{trend}
        </span>
        <span className="text-xs text-text-muted">{t('analytics.vsPrevPeriod') || 'vs previous period'}</span>
      </div>
    </Card>
  );
}

function EmptyChart({ message }: { message: string }) {
  return (
    <div className="flex items-center justify-center h-full">
      <div className="text-center text-text-muted">
        <Calendar className="h-12 w-12 mx-auto mb-4" strokeWidth={1.5} />
        <p>{message}</p>
      </div>
    </div>
  );
}
