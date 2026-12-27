/**
 * Cyber Shield AI — Global Horizontal Header.
 * Left: Gradient Shield logo (28x28) + brand name
 * Center: Navigation pill with active highlight
 * Right: Search, Notifications, Settings, Profile, Mobile drawer
 */
import {
  Search,
  Bell,
  Settings,
  User,
  Menu,
  X,
} from 'lucide-react';
import { useState, useEffect, useRef, useCallback } from 'react';
import { Link, useLocation, NavLink } from 'react-router-dom';
import { useLanguage } from '../context/LanguageContext';
import type { Language } from '../i18n/translations';
import { useTheme } from '../context/ThemeContext';
import { Button } from './ui/Button';
import { NotificationPopup } from './ui/NotificationPopup';
import { api } from '../services/api';
import { useAuth, useAccountText } from '../context/AuthContext';

const NAV_ITEMS = [
  { path: '/', labelKey: 'nav.dashboard', icon: 'layout' },
  { path: '/scanners', labelKey: 'nav.scanners', icon: 'scan' },
  { path: '/history', labelKey: 'nav.history', icon: 'history' },
  { path: '/analytics', labelKey: 'nav.analytics', icon: 'analytics' },
  { path: '/reports', labelKey: 'nav.reports', icon: 'file-text' },
  { path: '/settings', labelKey: 'nav.settings', icon: 'settings' },
  { path: '/safety', labelKey: 'nav.safety', icon: 'shield' },
] as const;

// Small inline SVG icons for nav items (avoid extra bundle)
const NavIcons: Record<string, React.ReactNode> = {
  layout: (
    <svg className="h-5 w-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <rect x="3" y="3" width="7" height="7" rx="1" strokeWidth="2" />
      <rect x="14" y="3" width="7" height="7" rx="1" strokeWidth="2" />
      <rect x="3" y="14" width="7" height="7" rx="1" strokeWidth="2" />
      <rect x="14" y="14" width="7" height="7" rx="1" strokeWidth="2" />
    </svg>
  ),
  scan: (
    <svg className="h-5 w-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path d="M3 7V5a2 2 0 0 1 2-2h2" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M17 3h2a2 2 0 0 1 2 2v2" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M21 17v2a2 2 0 0 1-2 2h-2" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M7 21H5a2 2 0 0 1-2-2v-2" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M7 12h10" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M12 7v10" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  ),
  history: (
    <svg className="h-5 w-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M3 3v5h5" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M12 7v5l4 2" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  ),
  analytics: (
    <svg className="h-5 w-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path d="M3 3v18h18" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="m19 9-5 5-4-4-3 3" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  ),
  'file-text': (
    <svg className="h-5 w-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M14 2v4a2 2 0 0 0 2 2h4" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M10 9H8" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M10 13H8" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M10 17H8" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  ),
  shield: (
    <svg className="h-5 w-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path d="M12 2L4 6v6c0 5 3.5 9 8 10 4.5-1 8-5 8-10V6l-8-4z" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  ),
  settings: (
    <svg className="h-5 w-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="12" cy="12" r="3" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  ),
};

export function Header() {
  const { user, logout } = useAuth();
  const w = useAccountText();
  const [logoutFailed, setLogoutFailed] = useState(false);
  const location = useLocation();
  const { t, language, setLanguage, languages } = useLanguage();
  const { theme, toggleTheme } = useTheme();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [notifications, setNotifications] = useState<Array<{ id: string; message: string; time: string; severity: 'info' | 'warning' | 'critical'; read?: boolean }>>([]);
  const [notificationPopupOpen, setNotificationPopupOpen] = useState(false);
  const [demoMode, setDemoMode] = useState(api.isDemoMode());
  const [languageMenuOpen, setLanguageMenuOpen] = useState(false);
  const [profileImage, setProfileImage] = useState<string | null>(() => {
    try { return localStorage.getItem(`cs-profile-image:${user.id}`); } catch { return null; }
  });

  const notificationsRef = useRef<HTMLDivElement>(null);
  const profileRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);

  // Close dropdowns on outside click
  useEffect(() => {
    function handleClickOutside(e: MouseEvent) {
      if (profileRef.current && !profileRef.current.contains(e.target as Node)) {
        setProfileOpen(false);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  // Sync demo mode
  useEffect(() => {
    const interval = setInterval(() => {
      setDemoMode(api.isDemoMode());
    }, 5000);
    return () => clearInterval(interval);
  }, []);

  // Add notification with deduplication
  const addNotification = useCallback((message: string, severity: 'info' | 'warning' | 'critical' = 'info') => {
    // Check if a similar notification was recently dismissed
    try {
      const dismissed = localStorage.getItem(`cs-notifications-dismissed:${user.id}`);
      const lastSeen = localStorage.getItem(`cs-notifications-lastSeen:${user.id}`);
      if (dismissed && lastSeen) {
        const dismissedIds = JSON.parse(dismissed) as string[];
        // If notification with same message was dismissed after lastSeen, don't re-add
        const existing = notifications.find(n => n.message === message);
        if (existing && dismissedIds.includes(existing.id)) {
          return; // Don't re-add dismissed notification
        }
      }
    } catch { /* ignore */ }

    const id = `notif-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
    const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    setNotifications(prev => {
      // Check for duplicate message
      if (prev.some(n => n.message === message)) return prev;
      return [{ id, message, time, severity, read: false }, ...prev];
    });
  }, [notifications]);

  const dismissNotification = useCallback((id: string) => {
    setNotifications(prev => prev.map(n => n.id === id ? { ...n, read: true } : n));
  }, []);

  const markAllRead = useCallback(() => {
    setNotifications(prev => prev.map(n => ({ ...n, read: true })));
  }, []);

  // Real notifications derived from actual backend scan history.
  // Only high-risk scans become alert notifications; nothing is fabricated.
  // Runs once on mount (and when demo-mode ends, to re-check real data).
  const historyNotifiedRef = useRef(false);
  useEffect(() => {
    if (historyNotifiedRef.current) return;
    if (demoMode) return; // history would be demo data; demo notices below apply
    historyNotifiedRef.current = true;
    let cancelled = false;
    (async () => {
      try {
        const res: any = await api.getHistory({ page: 1, page_size: 20, verdict: 'high_risk' });
        const items: any[] = Array.isArray(res?.items) ? res.items : [];
        if (cancelled || items.length === 0) return;
        const when = (ts?: string) => {
          if (!ts) return '';
          const d = new Date(ts);
          return Number.isNaN(d.getTime()) ? '' : d.toLocaleString();
        };
        // addNotification is stable via useCallback dep below; call sequentially
        for (const item of items.slice(0, 5)) {
          const typeLabel = item?.scan_type ? `${item.scan_type} scan` : 'Scan';
          const timeStr = when(item?.created_at);
          const msg = `High-risk ${typeLabel} detected${timeStr ? ` — ${timeStr}` : ''}`;
          addNotification(msg, 'critical');
        }
      } catch {
        /* history unavailable — popup simply stays empty (no fabricated alerts) */
      }
    })();
    return () => { cancelled = true; };
  }, [demoMode, addNotification]);

  // Demo-mode notices (only when backend unreachable; clearly demo data)
  useEffect(() => {
    if (demoMode && notifications.length === 0) {
      addNotification('Welcome to Cyber Shield AI! Start scanning to detect threats.', 'info');
      addNotification('Backend is in demo mode — scan results use sample data.', 'warning');
    }
  }, [demoMode, notifications.length, addNotification]);

  // Sync profile image changes
  useEffect(() => {
    const sync = () => {
      try { setProfileImage(localStorage.getItem(`cs-profile-image:${user.id}`)); } catch { /* ignore */ }
    };
    window.addEventListener('storage', sync);
    const id = setInterval(sync, 1000);
    return () => { window.removeEventListener('storage', sync); clearInterval(id); };
  }, []);

  // Load dismissed notifications from localStorage on mount
  useEffect(() => {
    try {
      const dismissed = localStorage.getItem(`cs-notifications-dismissed:${user.id}`);
      if (dismissed) {
        const dismissedIds = JSON.parse(dismissed) as string[];
        setNotifications(prev => prev.filter(n => !dismissedIds.includes(n.id)));
      }
    } catch { /* ignore */ }
  }, []);

  // Persist dismissed notifications to localStorage
  useEffect(() => {
    try {
      const dismissedIds = notifications.filter(n => n.read).map(n => n.id);
      if (dismissedIds.length > 0) {
        localStorage.setItem(`cs-notifications-dismissed:${user.id}`, JSON.stringify(dismissedIds));
      }
    } catch { /* ignore */ }
  }, [notifications]);

  // Update lastSeen when popup opens to avoid re-flagging old notifications on refresh
  useEffect(() => {
    if (notificationPopupOpen) {
      try {
        localStorage.setItem(`cs-notifications-lastSeen:${user.id}`, Date.now().toString());
      } catch { /* ignore */ }
    }
  }, [notificationPopupOpen]);

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault();
    if (searchQuery.trim()) {
      // Navigate to history with search query
      window.location.href = `/history?search=${encodeURIComponent(searchQuery.trim())}`;
    }
  };

  return (
    <header className="fixed top-0 left-0 right-0 z-40 h-14 bg-header/95 backdrop-blur-sm border-b border-border cs-scroll">
      <div className="h-full max-w-[1400px] mx-auto px-2 sm:px-4 flex items-center justify-between gap-2 sm:gap-4 min-w-0">
        {/* LEFT: Logo + Brand */}
        <div className="flex items-center gap-3 shrink-0">
          <Link to="/" className="flex items-center gap-2" aria-label={t('brand.name')}>
            <img src="/cyber-shield-logo.png" alt="" className="h-10 w-10 object-contain flex-shrink-0" aria-hidden="true" />
          </Link>
        </div>

        {/* CENTER: Navigation Pill */}
        <nav className="hidden xl:flex flex-1 min-w-0 justify-center" aria-label="Main navigation">
          <div className="flex items-center gap-1 bg-header border border-border rounded-pill px-1 py-1 min-w-0 max-w-full overflow-x-auto [scrollbar-width:none]">
            {NAV_ITEMS.map((item) => {
              const Icon = NavIcons[item.icon] || null;
              const isActive = location.pathname === item.path || (item.path !== '/' && location.pathname.startsWith(item.path));
              return (
                <NavLink
                  key={item.path}
                  to={item.path}
                  className={({ isActive: active }) => `
                    flex shrink-0 whitespace-nowrap items-center gap-2 px-3 py-1.5 rounded-pill text-sm font-medium transition-all duration-150
                    ${active
                      ? 'bg-primary text-white shadow-[0_2px_8px_0_rgba(244,119,33,0.3)]'
                      : 'text-text-secondary hover:text-text hover:bg-card'
                    }
                  `}
                  aria-current={isActive ? 'page' : undefined}
                >
                  {Icon}
                  <span>{t(item.labelKey)}</span>
                </NavLink>
              );
            })}
          </div>
        </nav>

        {/* RIGHT: Actions */}
        <div className="flex items-center gap-1 sm:gap-2 shrink-0">
          {/* Search (desktop) */}
          <div className="hidden xl:block relative">
            <form onSubmit={handleSearch} className="relative">
              <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-text-muted" aria-hidden="true" />
              <input
                ref={searchRef}
                type="search"
                placeholder={t('action.search')}
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="w-28 2xl:w-44 pl-10 pr-4 py-1.5 bg-card border border-border rounded-pill text-sm text-text placeholder:text-text-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 focus-visible:ring-offset-header"
                aria-label={t('action.search')}
              />
            </form>
          </div>

          {/* Theme Toggle: compact screens also have this in the drawer */}
          <div className="hidden sm:block">
          <Button
            variant="ghost"
            size="sm"
            onClick={toggleTheme}
            aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            className="h-9 w-9 p-0"
          >
            {theme === 'dark' ? (
              <svg className="h-5 w-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <circle cx="12" cy="12" r="5" strokeWidth="2" />
                <path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42" strokeWidth="2" strokeLinecap="round" />
              </svg>
            ) : (
              <svg className="h-5 w-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            )}
          </Button>
          </div>

          {/* Language Selector */}
          <div className="relative" style={{ zIndex: 30 }}>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setLanguageMenuOpen(!languageMenuOpen)}
              className="h-9 px-3 gap-1 bg-slate-50 rounded-md border border-slate-300 text-text-secondary hover:bg-slate-100 hover:text-text transition-colors"
              aria-haspopup="listbox"
              aria-expanded={languageMenuOpen}
            >
              <span className="text-xs font-medium text-text-secondary capitalize">{language.toUpperCase()}</span>
              <svg className="h-3.5 w-3.5 text-text-muted" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path d="M6 9l6 6 6-6" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </Button>
            {/* Clickable language dropdown */}
            <div
              className={`absolute right-0 top-full mt-1.5 bg-card border border-border rounded-xl shadow-card-hover min-w-[120px] py-1 transition-all duration-150 ${
                languageMenuOpen
                  ? 'opacity-100 visible pointer-events-auto'
                  : 'opacity-0 invisible pointer-events-none'
              }`}
            >
              {languages.map((lang) => (
                <button
                  key={lang.code}
                  onClick={() => setLanguage(lang.code)}
                  className={`w-full px-3 py-2 text-left text-sm transition-colors ${language === lang.code ? 'bg-primary/10 text-primary' : 'text-text-secondary hover:bg-border/50 hover:text-text'}`}
                >
                  {lang.label}
                </button>
              ))}
            </div>
          </div>

          {/* Notifications */}
          <div className="relative" ref={notificationsRef}>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setNotificationPopupOpen(!notificationPopupOpen)}
              aria-label={t('action.notifications')}
              aria-expanded={notificationPopupOpen}
              className="h-9 w-9 p-0 relative"
            >
              <Bell className="h-5 w-5" strokeWidth={2} />
              {notifications.length > 0 && (
                <span className="absolute -top-1 -right-1 h-4 w-4 bg-danger text-white text-[10px] font-bold rounded-full flex items-center justify-center">
                  {notifications.length > 9 ? '9+' : notifications.length}
                </span>
              )}
            </Button>

            <NotificationPopup
              isOpen={notificationPopupOpen}
              onClose={() => setNotificationPopupOpen(false)}
              notifications={notifications}
              onDismiss={dismissNotification}
              onMarkAllRead={markAllRead}
              autoDismissMs={8000}
            />
          </div>

          {/* Settings shortcut: compact screens use the drawer */}
          <div className="hidden sm:block">
          <Button
            variant="ghost"
            size="sm"
            asChild
            aria-label={t('action.settings')}
            className="h-9 w-9 p-0"
          >
            <Link to="/settings">
              <Settings className="h-5 w-5" strokeWidth={2} />
            </Link>
          </Button>
          </div>

          {/* Profile / Avatar */}
          <div className="relative z-40 shrink-0" ref={profileRef}>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setProfileOpen(!profileOpen)}
              aria-label={t('action.profile')}
              aria-expanded={profileOpen}
              className="h-9 w-9 p-0"
            >
              {profileImage ? (
                <div className="h-8 w-8 rounded-full overflow-hidden flex-shrink-0">
                  <img src={profileImage} alt="Profile" className="h-full w-full object-cover object-center" />
                </div>
              ) : (
                <div className="h-8 w-8 rounded-full bg-primary/20 flex items-center justify-center">
                  <User className="h-5 w-5 text-primary" strokeWidth={2} />
                </div>
              )}
            </Button>

            {profileOpen && (
              <div className="absolute right-0 top-full mt-2 w-48 bg-card border border-border rounded-xl shadow-card-hover animate-fade-in">
                <div className="px-4 py-3 border-b border-border">
                  <p className="font-medium text-text">{user.is_guest ? w('guestLabel') : user.username}</p>
                </div>
                <Link to="/settings" className="block px-4 py-2 text-sm text-text-secondary hover:text-text hover:bg-border/50 transition-colors" onClick={() => setProfileOpen(false)}>
                  {t('action.settings')}
                </Link>
                <hr className="my-1 border-border" />
                <button className="w-full px-4 py-2 text-left text-sm text-danger hover:bg-border/50 transition-colors" onClick={() => { setLogoutFailed(false); void logout().catch(() => setLogoutFailed(true)); }}>
                  {w('signout')}
                </button>
                {logoutFailed && <p role="alert" className="px-4 py-2 text-xs text-danger">{w('error')}</p>}
              </div>
            )}
          </div>

          {/* Mobile Menu Button */}
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setMobileMenuOpen(true)}
            aria-label={t('action.menu')}
            className="h-9 w-9 p-0 xl:hidden"
          >
            {mobileMenuOpen ? <X className="h-5 w-5" strokeWidth={2} /> : <Menu className="h-5 w-5" strokeWidth={2} />}
          </Button>
        </div>
      </div>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 h-[100dvh] z-50 xl:hidden animate-fade-in">
          <div
            className="absolute inset-0 bg-black/50"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
          <aside className="absolute top-0 right-0 bottom-0 w-72 bg-header border-l border-border flex flex-col animate-fade-in">
            <div className="p-4 border-b border-border flex items-center justify-between">
              <h2 className="font-semibold text-text">{t('action.menu')}</h2>
              <Button variant="ghost" size="sm" onClick={() => setMobileMenuOpen(false)} aria-label={t('action.close')}>
                <X className="h-5 w-5" strokeWidth={2} />
              </Button>
            </div>

            <div className="px-4 pt-4">
              <form onSubmit={(e) => { setMobileMenuOpen(false); handleSearch(e); }} className="relative">
                <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-text-muted" aria-hidden="true" />
                <input
                  type="search"
                  placeholder={t('action.search')}
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="w-full pl-9 pr-3 py-2 bg-card border border-border rounded-lg text-sm text-text"
                  aria-label={t('action.search')}
                />
              </form>
            </div>
            <nav className="flex-1 p-4 space-y-1 overflow-y-auto cs-scroll">
              {NAV_ITEMS.map((item) => {
                const Icon = NavIcons[item.icon] || null;
                const isActive = location.pathname === item.path || (item.path !== '/' && location.pathname.startsWith(item.path));
                return (
                  <Link
                    key={item.path}
                    to={item.path}
                    onClick={() => setMobileMenuOpen(false)}
                    className={`flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium transition-colors ${
                      isActive
                        ? 'bg-primary/10 text-primary'
                        : 'text-text-secondary hover:text-text hover:bg-card'
                    }`}
                  >
                    {Icon}
                    <span>{t(item.labelKey)}</span>
                  </Link>
                );
              })}
            </nav>

            <div className="p-4 border-t border-border space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-sm text-text-secondary">Theme</span>
                <Button variant="secondary" size="sm" onClick={toggleTheme} className="w-24">
                  {theme === 'dark' ? 'Light' : 'Dark'}
                </Button>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-sm text-text-secondary">Language</span>
                <select
                  value={language}
                  onChange={(e) => setLanguage(e.target.value as Language)}
                  className="px-2 py-1.5 bg-card border border-border rounded-lg text-sm text-text"
                >
                  {languages.map((l) => (
                    <option key={l.code} value={l.code}>{l.label}</option>
                  ))}
                </select>
              </div>
              {demoMode && (
                <div className="px-3 py-2 bg-primary/10 border border-primary/30 rounded-lg text-xs text-primary">
                  {t('common.demo')}
                </div>
              )}
            </div>
          </aside>
        </div>
      )}
    </header>
  );
}
