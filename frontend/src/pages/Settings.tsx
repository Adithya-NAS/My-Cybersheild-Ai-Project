/**
 * Cyber Shield AI — Settings Page.
 * Theme, language, account, notifications, and privacy preferences.
 */
import { useState, useEffect, useRef } from 'react';
import { Settings as SettingsIcon, Palette, Globe, User, Bell, Shield, Save, RotateCcw, Check, Moon, Sun, Monitor, GitBranch, RefreshCw, History, AlertCircle, Loader2 } from 'lucide-react';
import { useLanguage } from '../context/LanguageContext';
import { api } from '../services/api';
import { AccountPanel, useAuth, useAccountText } from '../context/AuthContext';
import { Card } from '../components/ui';
import { Button } from '../components/ui';
import { Tabs, TabsList, TabsTrigger, TabsContent } from '../components/ui/Tabs';

type Theme = 'dark' | 'light' | 'system';
type Language = 'en' | 'kn' | 'hi';

interface Settings {
  theme: Theme;
  language: Language;
  email: string;
  name: string;
  notifications: {
    scanComplete: boolean;
    highRisk: boolean;
    weeklyReport: boolean;
    productUpdates: boolean;
  };
  privacy: {
    saveHistory: boolean;
    analytics: boolean;
    crashReports: boolean;
  };
}

const DEFAULT_SETTINGS: Settings = {
  theme: 'dark',
  language: 'en',
  email: '',
  name: '',
  notifications: {
    scanComplete: true,
    highRisk: true,
    weeklyReport: false,
    productUpdates: false,
  },
  privacy: {
    saveHistory: true,
    analytics: true,
    crashReports: true,
  },
};

const THEME_OPTIONS: { value: Theme; label: string; icon: React.ReactNode }[] = [
  { value: 'dark', label: 'Dark', icon: <Moon className="h-5 w-5" /> },
  { value: 'light', label: 'Light', icon: <Sun className="h-5 w-5" /> },
  { value: 'system', label: 'System', icon: <Monitor className="h-5 w-5" /> },
];

const LANGUAGE_OPTIONS: { value: Language; label: string; flag: string }[] = [
  { value: 'en', label: 'English', flag: '🇬🇧' },
  { value: 'kn', label: 'ಕನ್ನಡ', flag: '🇮🇳' },
  { value: 'hi', label: 'हिन्दी', flag: '🇮🇳' },
];

type VcsStatus = Awaited<ReturnType<typeof api.getVcsStatus>>;

function VcsFileList({ title, files, colorClass }: { title: string; files: string[]; colorClass: string }) {
  return (
    <div>
      <p className="text-sm font-medium text-text mb-1.5">
        {title} <span className="text-text-muted">({files.length})</span>
      </p>
      {files.length === 0 ? (
        <p className="text-xs text-text-muted">None</p>
      ) : (
        <ul className={`space-y-1 max-h-32 overflow-y-auto cs-scroll text-xs font-mono ${colorClass}`}>
          {files.slice(0, 50).map((f) => (
            <li key={f} className="truncate" title={f}>{f}</li>
          ))}
          {files.length > 50 && <li className="text-text-muted">…and {files.length - 50} more</li>}
        </ul>
      )}
    </div>
  );
}

function VcsSection() {
  const [vcs, setVcs] = useState<VcsStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [showHistory, setShowHistory] = useState(false);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getVcsStatus();
      setVcs(data);
      if (!data.available && data.error) setError(data.error);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load Git status');
      setVcs(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { load(); }, []);

  return (
    <Card className="p-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-4">
        <h3 className="font-semibold text-text flex items-center gap-2">
          <GitBranch className="h-5 w-5 text-primary" />
          Version Control (Git)
        </h3>
        <div className="flex gap-2">
          <Button variant="secondary" size="sm" onClick={load} disabled={loading}>
            {loading ? <Loader2 className="h-4 w-4 mr-2 animate-spin" /> : <RefreshCw className="h-4 w-4 mr-2" />}
            Refresh Git Status
          </Button>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setShowHistory((s) => !s)}
            disabled={!vcs?.available || (vcs?.recent_commits?.length ?? 0) === 0}
          >
            <History className="h-4 w-4 mr-2" />
            {showHistory ? 'Hide History' : 'View Recent Commits'}
          </Button>
        </div>
      </div>

      {loading && !vcs ? (
        <div className="flex items-center gap-2 text-sm text-text-secondary py-4">
          <Loader2 className="h-4 w-4 animate-spin" /> Loading Git status…
        </div>
      ) : error && !vcs?.available ? (
        <div className="flex items-start gap-2 text-sm text-danger">
          <AlertCircle className="h-4 w-4 mt-0.5 flex-shrink-0" />
          <span className="break-words">Git status unavailable: {error}</span>
        </div>
      ) : vcs ? (
        <div className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-2 text-sm">
            <div className="flex justify-between gap-3">
              <span className="text-text-secondary">Repository</span>
              <span className="text-text font-mono truncate" title={vcs.repository_path ?? undefined}>{vcs.repository_name ?? '—'}</span>
            </div>
            <div className="flex justify-between gap-3">
              <span className="text-text-secondary">Path</span>
              <span className="text-text font-mono truncate" title={vcs.repository_path ?? undefined}>{vcs.repository_path ?? '—'}</span>
            </div>
            <div className="flex justify-between gap-3">
              <span className="text-text-secondary">Branch</span>
              <span className="text-text font-mono">{vcs.branch ?? '—'}</span>
            </div>
            <div className="flex justify-between gap-3">
              <span className="text-text-secondary">HEAD</span>
              <span className="text-text font-mono" title={vcs.head_full_hash ?? undefined}>{vcs.head_hash ?? '—'}</span>
            </div>
            <div className="flex justify-between gap-3 sm:col-span-2">
              <span className="text-text-secondary shrink-0">HEAD Message</span>
              <span className="text-text truncate" title={vcs.head_message ?? undefined}>{vcs.head_message ?? '—'}</span>
            </div>
            <div className="flex justify-between gap-3">
              <span className="text-text-secondary">Working Tree</span>
              <span className={vcs.clean ? 'text-safe font-medium' : 'text-warning font-medium'}>
                {vcs.clean == null ? '—' : vcs.clean ? 'Clean' : 'Dirty (uncommitted changes)'}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 pt-2 border-t border-border">
            <VcsFileList title="Modified" files={vcs.modified} colorClass="text-warning" />
            <VcsFileList title="Added (staged)" files={vcs.added} colorClass="text-safe" />
            <VcsFileList title="Deleted" files={vcs.deleted} colorClass="text-danger" />
            <VcsFileList title="Untracked" files={vcs.untracked} colorClass="text-text-secondary" />
          </div>

          {showHistory && (
            <div className="pt-3 border-t border-border">
              <p className="text-sm font-medium text-text mb-2">Recent Commit History</p>
              {vcs.recent_commits.length === 0 ? (
                <p className="text-xs text-text-muted">No commits found.</p>
              ) : (
                <ul className="space-y-1.5 text-xs">
                  {vcs.recent_commits.map((c) => (
                    <li key={c.hash} className="flex flex-col sm:flex-row sm:gap-3">
                      <span className="font-mono text-primary shrink-0">{c.hash}</span>
                      <span className="text-text truncate flex-1" title={c.message}>{c.message}</span>
                      <span className="text-text-muted shrink-0">{c.date}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}

          <p className="text-xs text-text-muted">
            Read-only view of the live repository. No commits, pushes, resets, or branch changes are performed here.
          </p>
        </div>
      ) : null}
    </Card>
  );
}

export function Settings() {
  const { user } = useAuth();
  const w = useAccountText();
  const { t, setLanguage: setContextLanguage } = useLanguage();
  const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS);
  const [hasChanges, setHasChanges] = useState(false);
  const [saved, setSaved] = useState(false);
  const [profileImage, setProfileImage] = useState<string | null>(() => {
    try { return localStorage.getItem(`cs-profile-image:${user.id}`); } catch { return null; }
  });
  const profileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const saved = localStorage.getItem(`settings:${user.id}`);
    if (saved) {
      try {
        setSettings({ ...DEFAULT_SETTINGS, ...JSON.parse(saved) });
      } catch (e) {
        console.error('Failed to load settings:', e);
      }
    }
  }, []);

  const updateSetting = <K extends keyof Settings>(key: K, value: Settings[K]) => {
    setSettings(prev => ({ ...prev, [key]: value }));
    setHasChanges(true);
    setSaved(false);
  };

  const updateNestedSetting = <K extends keyof Settings, NK extends keyof Settings[K]>(
    key: K,
    nestedKey: NK,
    value: Settings[K][NK]
  ) => {
    setSettings(prev => ({
      ...prev,
      [key]: { ...(prev[key] as object), [nestedKey]: value },
    }));
    setHasChanges(true);
    setSaved(false);
  };

  const handleSave = () => {
    localStorage.setItem(`settings:${user.id}`, JSON.stringify(settings));
    if (settings.theme === 'dark' || settings.theme === 'light') {
      document.documentElement.setAttribute('data-theme', settings.theme);
    } else {
      document.documentElement.removeAttribute('data-theme');
    }
    setContextLanguage(settings.language);
    setHasChanges(false);
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  const handleReset = () => {
    setSettings(DEFAULT_SETTINGS);
    setHasChanges(true);
    setSaved(false);
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-text">{t('nav.settings')}</h1>
          <p className="text-text-secondary mt-1">{t('settings.desc')}</p>
        </div>
        <div className="flex gap-3">
          {hasChanges && (
            <Button variant="ghost" onClick={handleReset}>
              <RotateCcw className="h-4 w-4 mr-2" />
              {t('action.reset') || 'Reset'}
            </Button>
          )}
          <Button onClick={handleSave} disabled={!hasChanges}>
            {saved ? (
              <>
                <Check className="h-4 w-4 mr-2" />
                {t('settings.saved') || 'Saved'}
              </>
            ) : (
              <>
                <Save className="h-4 w-4 mr-2" />
                {t('action.save') || 'Save Changes'}
              </>
            )}
          </Button>
        </div>
      </div>

      {/* Settings Tabs */}
      <Tabs defaultValue="general" className="w-full">
        <TabsList className="w-full max-w-2xl mx-auto grid grid-cols-5 mb-6">
          <TabsTrigger value="general">
            <SettingsIcon className="h-4 w-4 mr-1" />
            <span className="hidden sm:inline">{t('settings.tabs.general') || 'General'}</span>
          </TabsTrigger>
          <TabsTrigger value="appearance">
            <Palette className="h-4 w-4 mr-1" />
            <span className="hidden sm:inline">{t('settings.tabs.appearance') || 'Appearance'}</span>
          </TabsTrigger>
          <TabsTrigger value="account">
            <User className="h-4 w-4 mr-1" />
            <span className="hidden sm:inline">{t('settings.tabs.account') || 'Account'}</span>
          </TabsTrigger>
          <TabsTrigger value="notifications">
            <Bell className="h-4 w-4 mr-1" />
            <span className="hidden sm:inline">{t('settings.tabs.notifications') || 'Notifications'}</span>
          </TabsTrigger>
          <TabsTrigger value="privacy">
            <Shield className="h-4 w-4 mr-1" />
            <span className="hidden sm:inline">{t('settings.tabs.privacy') || 'Privacy'}</span>
          </TabsTrigger>
        </TabsList>

        {/* General Tab */}
        <TabsContent value="general" className="animate-fade-in space-y-6">
          <Card className="p-6">
            <h3 className="font-semibold text-text mb-4 flex items-center gap-2">
              <Globe className="h-5 w-5 text-primary" />
              {t('settings.language') || 'Language & Region'}
            </h3>
            <div className="space-y-4">
              <div>
                <label className="block text-sm font-medium text-text mb-2">
                  {t('settings.language') || 'Language'}
                </label>
                <div className="grid grid-cols-3 gap-3">
                  {LANGUAGE_OPTIONS.map(lang => (
                    <button
                      key={lang.value}
                      onClick={() => updateSetting('language', lang.value)}
                      className={`p-4 rounded-xl border-2 transition-all text-left ${
                        settings.language === lang.value
                          ? 'border-primary bg-primary/5'
                          : 'border-border hover:border-primary/50'
                      }`}
                    >
                      <span className="text-2xl mb-1 block">{lang.flag}</span>
                      <span className="font-medium text-text">{lang.label}</span>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </Card>

          <Card className="p-6">
            <h3 className="font-semibold text-text mb-4">{t('settings.about') || 'About'}</h3>
            <div className="space-y-3 text-sm">
              <div className="flex justify-between">
                <span className="text-text-secondary">{t('settings.version') || 'Version'}</span>
                <span className="text-text font-mono">v2.1.2.0</span>
              </div>
              <div className="flex justify-between">
                <span className="text-text-secondary">{t('settings.build') || 'Build'}</span>
                <span className="text-text font-mono">2026.12.18</span>
              </div>
              <div className="flex justify-between">
                <span className="text-text-secondary">{t('settings.copyright') || 'Copyright'}</span>
                <span className="text-text">© 2024 Cyber Shield AI</span>
              </div>
              <div className="pt-3 border-t border-border space-y-3">
                <div className="flex justify-between">
                  <span className="text-text-secondary">{t('settings.madeBy') || 'Made By'}</span>
                  <span className="text-text min-w-0 break-words">
                    Adithya N, Lohith P Nyamati, Dhruva P, Sharath
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-text-secondary">{t('settings.batch') || 'Batch'}</span>
                  <span className="text-text">2024–2027</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-text-secondary">{t('settings.institution') || 'Institution'}</span>
                  <span className="text-text">Government Polytechnic Soraba-139</span>
                </div>
              </div>
            </div>
          </Card>
        </TabsContent>

        {/* Appearance Tab */}
        <TabsContent value="appearance" className="animate-fade-in space-y-6">
          <Card className="p-6">
            <h3 className="font-semibold text-text mb-4 flex items-center gap-2">
              <Palette className="h-5 w-5 text-primary" />
              {t('settings.theme') || 'Theme'}
            </h3>
            <div className="grid grid-cols-3 gap-4">
              {THEME_OPTIONS.map(theme => (
                <button
                  key={theme.value}
                  onClick={() => updateSetting('theme', theme.value)}
                  className={`p-6 rounded-xl border-2 transition-all ${
                    settings.theme === theme.value
                      ? 'border-primary bg-primary/5'
                      : 'border-border hover:border-primary/50'
                  }`}
                >
                  <div className="flex flex-col items-center gap-3">
                    {theme.icon}
                    <span className="font-medium text-text">{t(`settings.theme.${theme.value}`) || theme.label}</span>
                    {settings.theme === theme.value && (
                      <Check className="h-4 w-4 text-primary" />
                    )}
                  </div>
                </button>
              ))}
            </div>
            <p className="text-sm text-text-muted mt-4">
              {t('settings.themeLabel') || 'Choose your preferred color scheme. System will match your device settings.'}
            </p>
          </Card>

          <Card className="p-6">
            <h3 className="font-semibold text-text mb-4">{t('settings.preview') || 'Preview'}</h3>
            <div className="p-4 bg-card border border-border rounded-xl">
              <div className="flex items-center justify-between mb-3">
                <span className="font-medium text-text">{t('settings.previewTitle') || 'Sample Card'}</span>
                <span className="px-2 py-1 text-xs bg-safe/10 text-safe rounded-full">
                  {t('verdict.safe')}
                </span>
              </div>
              <p className="text-sm text-text-secondary">
                {t('settings.previewDesc') || 'This is how content will appear with your selected theme.'}
              </p>
              <div className="mt-3">
                <Button size="sm">{t('settings.previewButton') || 'Sample Button'}</Button>
              </div>
            </div>
          </Card>
        </TabsContent>

        {/* Account Tab */}
        <TabsContent value="account" className="animate-fade-in space-y-6">
          <Card className="p-6">
            <h3 className="font-semibold text-text mb-4 flex items-center gap-2">
              <User className="h-5 w-5 text-primary" />
              Profile Image
            </h3>
            <div className="flex items-center gap-4">
              {profileImage ? (
                <div className="h-16 w-16 rounded-full overflow-hidden flex-shrink-0">
                  <img src={profileImage} alt="Profile" className="h-full w-full object-cover object-center" />
                </div>
              ) : (
                <div className="h-16 w-16 rounded-full bg-primary/20 flex items-center justify-center">
                  <User className="h-8 w-8 text-primary" />
                </div>
              )}
              <div className="flex gap-2">
                <input ref={profileInputRef} type="file" accept="image/*" className="hidden" onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (!f) return;
                  const reader = new FileReader();
                  reader.onload = () => {
                    try {
                      const data = String(reader.result);
                      localStorage.setItem(`cs-profile-image:${user.id}`, data);
                      setProfileImage(data);
                    } catch { /* ignore */ }
                  };
                  reader.readAsDataURL(f);
                }} />
                <Button variant="secondary" size="sm" onClick={() => profileInputRef.current?.click()}>Upload</Button>
                <Button variant="ghost" size="sm" onClick={() => { try { localStorage.removeItem(`cs-profile-image:${user.id}`); } catch {} setProfileImage(null); }}>Remove</Button>
              </div>
            </div>
          </Card>
          <AccountPanel />
        </TabsContent>

        {/* Notifications Tab */}
        <TabsContent value="notifications" className="animate-fade-in space-y-6">
          <Card className="p-6">
            <h3 className="font-semibold text-text mb-4 flex items-center gap-2">
              <Bell className="h-5 w-5 text-primary" />
              {t('settings.notificationPrefs') || 'Notification Preferences'}
            </h3>
            <div className="space-y-4">
              {[
                { key: 'scanComplete' as const, label: t('settings.notif.scanComplete') || 'Scan Complete', desc: t('settings.notif.scanCompleteDesc') || 'Receive notifications when scans finish' },
                { key: 'highRisk' as const, label: t('settings.notif.highRisk') || 'High Risk Alerts', desc: t('settings.notif.highRiskDesc') || 'Get notified about high-risk detections' },
                { key: 'weeklyReport' as const, label: t('settings.notif.weeklyReport') || 'Weekly Report', desc: t('settings.notif.weeklyReportDesc') || 'Receive weekly summary of your activity' },
                { key: 'productUpdates' as const, label: t('settings.notif.productUpdates') || 'Product Updates', desc: t('settings.notif.productUpdatesDesc') || 'News about new features and improvements' },
              ].map(notif => (
                <div key={notif.key} className="flex items-center justify-between py-3">
                  <div>
                    <p className="font-medium text-text">{notif.label}</p>
                    <p className="text-sm text-text-secondary">{notif.desc}</p>
                  </div>
                  <button
                    onClick={() => updateNestedSetting('notifications', notif.key, !settings.notifications[notif.key])}
                    className={`relative w-11 h-6 rounded-full transition-colors ${
                      settings.notifications[notif.key] ? 'bg-primary' : 'bg-border'
                    }`}
                  >
                    <span
                      className={`absolute top-1 left-1 w-4 h-4 bg-white rounded-full transition-transform ${
                        settings.notifications[notif.key] ? 'translate-x-5' : ''
                      }`}
                    />
                  </button>
                </div>
              ))}
            </div>
          </Card>
        </TabsContent>

        {/* Privacy Tab */}
        <TabsContent value="privacy" className="animate-fade-in space-y-6">
          <Card className="p-6">
            <h3 className="font-semibold text-text mb-4 flex items-center gap-2">
              <Shield className="h-5 w-5 text-primary" />
              {t('settings.privacySettings') || 'Privacy Settings'}
            </h3>
            <p className="text-xs text-text-muted">{w('localPrefs')}</p>
            <div className="space-y-4">
              {[
                { key: 'analytics' as const, label: t('settings.priv.analytics') || 'Usage Analytics', desc: t('settings.priv.analyticsDesc') || 'Help improve the app by sharing anonymous usage data' },
                { key: 'crashReports' as const, label: t('settings.priv.crashReports') || 'Crash Reports', desc: t('settings.priv.crashReportsDesc') || 'Automatically send error reports to developers' },
              ].map(privacy => (
                <div key={privacy.key} className="flex items-center justify-between py-3">
                  <div>
                    <p className="font-medium text-text">{privacy.label}</p>
                    <p className="text-sm text-text-secondary">{privacy.desc}</p>
                  </div>
                  <button
                    onClick={() => updateNestedSetting('privacy', privacy.key, !settings.privacy[privacy.key])}
                    className={`relative w-11 h-6 rounded-full transition-colors ${
                      settings.privacy[privacy.key] ? 'bg-primary' : 'bg-border'
                    }`}
                  >
                    <span
                      className={`absolute top-1 left-1 w-4 h-4 bg-white rounded-full transition-transform ${
                        settings.privacy[privacy.key] ? 'translate-x-5' : ''
                      }`}
                    />
                  </button>
                </div>
              ))}
            </div>
          </Card>

          <VcsSection />

          <Card className="p-6">
            <h3 className="font-semibold text-text mb-4">{t('settings.dataRetention') || 'Data Retention'}</h3>
            <p className="text-sm text-text-secondary mb-4">
              {w('privacy')}
            </p>
            <div className="flex items-center gap-2 text-sm text-text-muted">
              <Shield className="h-4 w-4" />
              <span>{w('storage')}</span>
            </div>
          </Card>
        </TabsContent>
      </Tabs>

    </div>
  );
}
