/**
 * Cyber Shield AI — Premium Dashboard Page.
 * Stats cards, System Health (preserved position), Threat Intelligence,
 * Performance Overview, Recent Alerts, Quick Actions, Recent Activity.
 * All with live data from backend APIs, animations, and responsive design.
 */
import { useEffect, useState, useMemo } from 'react';
import {
  Shield,
  Scan,
  AlertCircle,
  CheckCircle,
  XCircle,
  Plus,
  TrendingUp,
  TrendingDown,
  Activity,
  Zap,
  Target,
  ShieldCheck,
  ArrowUpRight,
  ArrowDownRight,
} from 'lucide-react';
import { useLanguage } from '../context/LanguageContext';
import { api } from '../services/api';
import { Card } from '../components/ui';
import { Button } from '../components/ui';
import { SemiCircularGauge } from '../components/ui';
import { Link, useNavigate } from 'react-router-dom';
import type { StatsOverview, HealthStatus } from '../types';

// ——————————————————————————————————————————————
// Types & Constants
// ——————————————————————————————————————————————

interface ThreatIntelItem {
  type: string;
  count: number;
  trend: number; // percentage change
  trendLabel: string;
  icon: React.ReactNode;
  color: string;
  bgColor: string;
}

interface PerformanceMetric {
  label: string;
  value: string | number;
  unit?: string;
  trend: number;
  icon: React.ReactNode;
  color: string;
}

const QUICK_ACTIONS = [
  { path: '/scan/url', icon: Scan, labelKey: 'scanner.url.title', descKey: 'scanner.url.desc' },
  { path: '/scan/qr', icon: Scan, labelKey: 'scanner.qr.title', descKey: 'scanner.qr.desc' },
];


// ——————————————————————————————————————————————
// Chart Components (Recharts with theme support)
// ——————————————————————————————————————————————


// ——————————————————————————————————————————————
// Dashboard Component
// ——————————————————————————————————————————————

export function Dashboard() {
  const { t } = useLanguage();
  const navigate = useNavigate();
  const [stats, setStats] = useState<StatsOverview | null>(null);
  // recentScans removed (unused)
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [detailedStats, setDetailedStats] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadData() {
      try {
        const [statsRes, healthRes, detailedRes] = await Promise.all([
          api.getStatsOverview(),
          api.healthCheck(),
          api.getDetailedStats(),
        ]);
        setStats(statsRes);
        setHealth(healthRes);
        setDetailedStats(detailedRes);
      } catch (err) {
        setError(err instanceof Error ? err.message : t('common.error'));
      } finally {
        setLoading(false);
      }
    }
    loadData();
  }, []);

  // Backend /health returns checks.models.{text_classifier,url_classifier}.ready;
  // derive a single models_loaded flag from it (fixes contract mismatch).
  const modelsLoaded =
    health?.models_loaded ??
    (health?.checks?.models
      ? Boolean(
          (health.checks.models.text_classifier as any)?.ready &&
            (health.checks.models.url_classifier as any)?.ready,
        )
      : undefined);

  // Compute threat intelligence from stats.
  // No fabricated trend percentages: previous-period comparisons are not
  // available from the stats endpoints, so trend is 0 / "—" rather than
  // invented numbers.
  const threatIntel = useMemo((): ThreatIntelItem[] => {
    if (!stats) {
      return [
        { type: t('verdict.high_risk'), count: 0, trend: 0, trendLabel: '—', icon: <Target className="h-5 w-5" />, color: 'var(--color-danger)', bgColor: 'var(--color-danger-bg)' },
        { type: t('verdict.suspicious'), count: 0, trend: 0, trendLabel: '—', icon: <Zap className="h-5 w-5" />, color: 'var(--color-warning)', bgColor: 'var(--color-warning-bg)' },
        { type: t('verdict.safe'), count: 0, trend: 0, trendLabel: '—', icon: <Activity className="h-5 w-5" />, color: 'var(--color-safe)', bgColor: 'var(--color-safe-bg)' },
      ];
    }

    const byVerdict = detailedStats?.by_verdict || {};
    return [
      {
        type: t('verdict.high_risk'),
        count: byVerdict.high_risk ?? stats.high_risk_count ?? 0,
        trend: 0,
        trendLabel: '—',
        icon: <Target className="h-5 w-5" />,
        color: 'var(--color-danger)',
        bgColor: 'var(--color-danger-bg)',
      },
      {
        type: t('verdict.suspicious'),
        count: byVerdict.suspicious ?? stats.suspicious_count ?? 0,
        trend: 0,
        trendLabel: '—',
        icon: <Zap className="h-5 w-5" />,
        color: 'var(--color-warning)',
        bgColor: 'var(--color-warning-bg)',
      },
      {
        type: t('verdict.safe'),
        count: byVerdict.safe ?? stats.safe_count ?? 0,
        trend: 0,
        trendLabel: '—',
        icon: <Activity className="h-5 w-5" />,
        color: 'var(--color-safe)',
        bgColor: 'var(--color-safe-bg)',
      },
    ];
  }, [stats, detailedStats, t]);

  // Performance metrics from detailed stats. Trends are 0 (no previous-period
  // data from the backend) instead of fabricated percentages.
  const performanceMetrics = useMemo((): PerformanceMetric[] => {
    // /stats/detailed avg_processing_time_ms is a per-type map; average it
    // across the types that were actually scanned, otherwise show '—'.
    const avgTimeRaw = detailedStats?.avg_processing_time_ms;
    let avgTime: number | null = null;
    if (avgTimeRaw && typeof avgTimeRaw === 'object') {
      const vals = Object.values(avgTimeRaw).filter(
        (v): v is number => typeof v === 'number' && Number.isFinite(v),
      );
      if (vals.length > 0) avgTime = vals.reduce((a, b) => a + b, 0) / vals.length;
    } else if (typeof avgTimeRaw === 'number') {
      avgTime = avgTimeRaw;
    }
    const avgRiskRaw = Number(stats?.average_risk_score);
    const avgRisk =
      stats?.average_risk_score != null && Number.isFinite(avgRiskRaw)
        ? Math.round(avgRiskRaw <= 1 ? avgRiskRaw * 100 : avgRiskRaw)
        : '—';
    return [
      { label: t('analytics.totalScans'), value: detailedStats?.overview?.total_scans ?? stats?.total_scans ?? 0, trend: 0, icon: <TrendingUp className="h-5 w-5" />, color: 'var(--color-primary)' },
      { label: 'Avg Response', value: avgTime != null ? Math.round(avgTime) : '—', unit: avgTime != null ? 'ms' : undefined, trend: 0, icon: <TrendingDown className="h-5 w-5" />, color: 'var(--color-safe)' },
      { label: 'Avg Risk', value: avgRisk, unit: avgRisk !== '—' ? '%' : undefined, trend: 0, icon: <Activity className="h-5 w-5" />, color: 'var(--color-warning)' },
      { label: 'Scans Today', value: detailedStats?.overview?.today_scans ?? stats?.today_scans ?? 0, trend: 0, icon: <Zap className="h-5 w-5" />, color: 'var(--color-warning)' },
    ];
  }, [stats, detailedStats, t]);

  if (loading) {
    return (
      <div className="flex h-[calc(100vh-3.5rem)] items-center justify-center">
        <div className="flex flex-col items-center gap-4 text-center">
          <div className="h-10 w-10 animate-spin rounded-full border-3 border-primary border-t-transparent" />
          <p className="text-text-secondary">{t('common.loading')}</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex h-[calc(100vh-3.5rem)] items-center justify-center p-6">
        <Card className="p-6 border-danger/50 max-w-md w-full">
          <div className="flex flex-col items-center gap-3 text-center">
            <AlertCircle className="h-10 w-10 text-danger" />
            <p className="text-text font-medium">{t('common.error')}</p>
            <p className="text-sm text-text-secondary">{error}</p>
            <Button variant="secondary" onClick={() => window.location.reload()}>
              {t('action.scan')}
            </Button>
          </div>
        </Card>
      </div>
    );
  }

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Welcome Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-text">{t('dashboard.welcome')}</h1>
          <p className="text-text-secondary mt-1">{t('dashboard.subtitle')}</p>
        </div>
        <div className="flex items-center gap-2">
          {health && (
            <span className={`flex items-center gap-1.5 px-3 py-1 rounded-pill text-xs font-medium ${
              modelsLoaded
                ? 'bg-safe/10 text-safe'
                : 'bg-warning/10 text-warning'
            }`}>
              <span className="h-2 w-2 rounded-full bg-current animate-pulse" />
              {modelsLoaded ? t('common.backendOnline') : t('common.demoMode')}
            </span>
          )}
        </div>
      </div>

      {/* Stats Cards Row — trend 0 renders as "—" (no previous-period data
          is provided by the backend; see StatCard). Verdict Distribution and
          Notifications/Recent Alerts sections were removed from the
          Dashboard per requirements. Scan History remains reachable via the
          sidebar (/history) and the Stats cards' verdict filters. */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title={t('dashboard.totalScans')}
          value={stats?.total_scans || 0}
          icon={<Shield className="h-6 w-6" />}
          iconBg="var(--color-primary-bg)"
          iconColor="var(--color-primary)"
          trend={0}
          trendLabel={t('analytics.vsPrevPeriod')}
        />
        <StatCard
          title={t('dashboard.safe')}
          value={stats?.safe_count || 0}
          icon={<CheckCircle className="h-6 w-6" />}
          iconBg="var(--color-safe-bg)"
          iconColor="var(--color-safe)"
          trend={0}
          trendLabel={t('analytics.vsPrevPeriod')}
          onClick={() => navigate('/history?verdict=safe')}
        />
        <StatCard
          title={t('dashboard.suspicious')}
          value={stats?.suspicious_count || 0}
          icon={<AlertCircle className="h-6 w-6" />}
          iconBg="var(--color-warning-bg)"
          iconColor="var(--color-warning)"
          trend={0}
          trendLabel={t('analytics.vsPrevPeriod')}
          onClick={() => navigate('/history?verdict=suspicious')}
        />
        <StatCard
          title={t('dashboard.highRisk')}
          value={stats?.high_risk_count || 0}
          icon={<XCircle className="h-6 w-6" />}
          iconBg="var(--color-danger-bg)"
          iconColor="var(--color-danger)"
          trend={0}
          trendLabel={t('analytics.vsPrevPeriod')}
          onClick={() => navigate('/history?verdict=high_risk')}
        />
      </div>

      {/* Threat Intelligence Cards */}
      <section aria-labelledby="threat-intel-heading" className="animate-slide-up">
        <div className="flex items-center justify-between mb-4">
          <h2 id="threat-intel-heading" className="text-lg font-semibold text-text flex items-center gap-2">
            <Target className="h-5 w-5 text-primary" />
            {t('analytics.threatTrends') || 'Threat Intelligence'}
          </h2>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4" role="list">
          {threatIntel.map((threat, index) => (
            <ThreatIntelCard key={threat.type} threat={threat} index={index} />
          ))}
        </div>
      </section>

      {/* Main Content Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: System Health + Quick Actions side by side */}
        <div className="lg:col-span-4 space-y-6">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {/* System Health Gauge */}
            <Card className="p-5 animate-fade-in">
              <h3 className="font-semibold text-text mb-4 flex items-center gap-2">
                <ShieldCheck className="h-5 w-5 text-safe" />
                {t('dashboard.systemHealth')}
              </h3>
              <div className="flex flex-col items-center gap-4">
                <SemiCircularGauge
                  value={
                    health?.status === 'healthy' ? 100 :
                    health?.status === 'degraded' ? 60 :
                    health?.status === 'unhealthy' ? 20 : 0
                  }
                  status={health?.status}
                  size={140}
                />
              </div>
            </Card>

            {}
            <div className="animate-slide-up" style={{ animationDelay: '100ms' }}>
              <Card className="p-5 h-full">
                <h3 className="font-semibold text-text mb-4 flex items-center gap-2">
                  <Zap className="h-5 w-5 text-primary" />
                  {t('dashboard.quickActions')}
                </h3>
                <div className="space-y-3">
                  {QUICK_ACTIONS.map((action, index) => {
                    const Icon = action.icon;
                    return (
                      <Link key={action.path} to={action.path} className="block">
                        <QuickActionButton
                          index={index}
                          icon={<Icon className="h-5 w-5 text-primary" />}
                          iconBg="var(--color-primary-bg)"
                          title={t(action.labelKey)}
                          description={t(action.descKey)}
                        />
                      </Link>
                    );
                  })}
                </div>
              </Card>
            </div>
          </div>
        </div>

        {/* Right Column: Performance Overview + Recent Alerts + Recent Activity */}
        <div className="lg:col-span-8 space-y-6">
          {/* Performance Overview */}
          <div className="animate-slide-up" style={{ animationDelay: '150ms' }}>
            <Card className="p-5">
              <div className="flex items-center justify-between mb-4">
                <h3 className="font-semibold text-text flex items-center gap-2">
                  <Target className="h-5 w-5 text-primary" />
                  {t('analytics.threatTrends') || 'Performance Overview'}
                </h3>
                <span className="text-xs text-text-muted">
                  {t('analytics.realTime') || 'Real-time metrics from backend'}
                </span>
              </div>
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
                {performanceMetrics.map((metric, index) => (
                  <PerformanceMetricCard key={metric.label} metric={metric} index={index} />
                ))}
              </div>
            </Card>
          </div>
        </div>
      </div>
    </div>
  );
}

// ——————————————————————————————————————————————
// Sub-components
// ——————————————————————————————————————————————

interface StatCardProps {
  title: string;
  value: number;
  icon: React.ReactNode;
  iconBg: string;
  iconColor: string;
  trend: number;
  trendLabel: string;
  onClick?: () => void;
}

function StatCard({ title, value, icon, iconBg, iconColor, trend, trendLabel, onClick }: StatCardProps) {
  const isPositive = trend > 0;
  return (
    <Card className={`p-5 relative overflow-hidden animate-fade-in ${onClick ? 'cursor-pointer hover:shadow-lg transition-shadow' : ''}`} onClick={onClick}>
      <div className="absolute top-0 right-0 h-24 w-24 bg-primary/5 rounded-full blur-2xl -translate-y-1/2 translate-x-1/2" aria-hidden="true" />
      <div className="relative flex items-start justify-between">
        <div>
          <p className="text-sm text-text-secondary">{title}</p>
          <p className="text-3xl font-bold text-text mt-1">{value.toLocaleString()}</p>
        </div>
        <div className={`h-12 w-12 rounded-xl flex items-center justify-center`} style={{ backgroundColor: iconBg, color: iconColor }}>
          {icon}
        </div>
      </div>
      <div className="mt-4 flex items-center gap-1.5">
        {trend === 0 ? (
          <span className="text-sm font-medium text-text-muted">—</span>
        ) : (
          <span className={`text-sm font-medium ${isPositive ? 'text-safe' : 'text-danger'}`}>
            {isPositive ? <ArrowUpRight className="h-3.5 w-3.5" /> : <ArrowDownRight className="h-3.5 w-3.5" />}
            {Math.abs(trend)}%
          </span>
        )}
        <span className="text-xs text-text-muted">{trendLabel}</span>
      </div>
    </Card>
  );
}

interface ThreatIntelCardProps {
  threat: ThreatIntelItem;
  index: number;
}

function ThreatIntelCard({ threat, index }: ThreatIntelCardProps) {
  const isPositive = threat.trend > 0;
  return (
    <div style={{ animationDelay: `${index * 50}ms` }}>
      <Card className="p-5 relative overflow-hidden animate-slide-up">
        <div role="listitem">
      <div className="flex items-start justify-between mb-4">
        <div className="h-10 w-10 rounded-lg flex items-center justify-center" style={{ backgroundColor: threat.bgColor, color: threat.color }}>
          {threat.icon}
        </div>
        <div className="text-right">
          {threat.trend === 0 ? (
            <p className="text-xs font-medium text-text-muted">—</p>
          ) : (
            <p className="text-xs font-medium" style={{ color: isPositive ? 'var(--color-safe)' : 'var(--color-danger)' }}>
              {isPositive ? '↑' : '↓'} {Math.abs(threat.trend)}%
            </p>
          )}
          <p className="text-xs text-text-muted">{threat.trendLabel}</p>
        </div>
      </div>
      <p className="text-2xl font-bold text-text">{threat.count.toLocaleString()}</p>
      <p className="text-sm text-text-secondary mt-1">{threat.type}</p>
      <div className="mt-4 h-1.5 w-full rounded-full overflow-hidden" style={{ backgroundColor: 'var(--color-border)' }}>
        <div
          className="h-full rounded-full transition-all duration-1000 ease-out"
          style={{
            backgroundColor: threat.color,
            width: Math.min(100, Math.max(5, (threat.count / (threat.count + 50)) * 100)) + '%',
          }}
        />
      </div>
        </div>
      </Card>
    </div>
  );
}


interface QuickActionButtonProps {
  index: number;
  icon: React.ReactNode;
  iconBg: string;
  title: string;
  description: string;
}

function QuickActionButton({ index, icon, iconBg, title, description }: QuickActionButtonProps) {
  return (
    <Button
      variant="secondary"
      className="w-full justify-start gap-3 h-auto py-3 group animate-slide-in"
      style={{ animationDelay: `${index * 50}ms` }}
    >
      <div className="h-10 w-10 rounded-lg flex items-center justify-center flex-shrink-0 transition-colors group-hover:scale-110" style={{ backgroundColor: iconBg }}>
        {icon}
      </div>
      <div className="flex-1 text-left min-w-0">
        <p className="font-medium text-text">{title}</p>
        <p className="text-xs text-text-secondary truncate">{description}</p>
      </div>
      <Plus className="h-5 w-5 text-text-muted group-hover:text-text transition-colors" />
    </Button>
  );
}

interface PerformanceMetricCardProps {
  metric: PerformanceMetric;
  index: number;
}

function PerformanceMetricCard({ metric, index }: PerformanceMetricCardProps) {
  const isPositive = metric.trend > 0;
  return (
    <div className="p-4 bg-card/50 rounded-xl border border-border/50 animate-fade-in" style={{ animationDelay: `${index * 50}ms` }}>
      <div className="flex items-center justify-between mb-2">
        <div className="h-8 w-8 rounded-lg flex items-center justify-center" style={{ backgroundColor: 'var(--color-border)', color: metric.color }}>
          {metric.icon}
        </div>
        {metric.trend === 0 ? (
          <span className="text-xs font-medium text-text-muted">—</span>
        ) : (
          <span className={`text-xs font-medium ${isPositive ? 'text-safe' : 'text-danger'}`}>
            {isPositive ? <ArrowUpRight className="h-3 w-3 inline" /> : <ArrowDownRight className="h-3 w-3 inline" />}
            {Math.abs(metric.trend)}%
          </span>
        )}
      </div>
      <p className="text-xs text-text-secondary mb-1">{metric.label}</p>
      <div className="flex items-baseline gap-1">
        <p className="text-xl font-bold text-text">{metric.value}</p>
        {metric.unit && <p className="text-sm text-text-muted">{metric.unit}</p>}
      </div>
    </div>
  );
}

// Notifications are intentionally NOT rendered on the Dashboard (kept as a
// separate Header popup / Notifications page). The previous Recent
// Alerts / AlertItemComponent block was removed: it referenced an undefined
// AlertItem type and an unimported Clock icon, and was never rendered.