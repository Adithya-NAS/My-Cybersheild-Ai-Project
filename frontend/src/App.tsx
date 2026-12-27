/**
 * Cyber Shield AI — Root App Component with Routing.
 * Pages are lazy-loaded for code splitting.
 */
import { Suspense, lazy } from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';
import { Header } from './components/Header';
import { useLanguage } from './context/LanguageContext';
import { AuthGate } from './context/AuthContext';

// Lazy-loaded pages
const Dashboard = lazy(() => import('./pages/Dashboard').then((m) => ({ default: m.Dashboard })));
const Scanners = lazy(() => import('./pages/Scanners').then((m) => ({ default: m.Scanners })));
const History = lazy(() => import('./pages/History').then((m) => ({ default: m.History })));
const Analytics = lazy(() => import('./pages/Analytics').then((m) => ({ default: m.Analytics })));
const Reports = lazy(() => import('./pages/Reports').then((m) => ({ default: m.Reports })));
const Settings = lazy(() => import('./pages/Settings').then((m) => ({ default: m.Settings })));
const ScanText = lazy(() => import('./pages/ScanText').then((m) => ({ default: m.ScanText })));
const ScanUrl = lazy(() => import('./pages/ScanUrl').then((m) => ({ default: m.ScanUrl })));
const ScanImage = lazy(() => import('./pages/ScanImage').then((m) => ({ default: m.ScanImage })));
const ScanQr = lazy(() => import('./pages/ScanQr').then((m) => ({ default: m.ScanQr })));
const SafetyTools = lazy(() => import('./pages/SafetyTools').then((m) => ({ default: m.SafetyTools })));

// Loading fallback
function PageLoader() {
  const { t } = useLanguage();
  return (
    <div className="flex h-[calc(100vh-3.5rem)] items-center justify-center">
      <div className="flex flex-col items-center gap-4 text-center">
        <div className="h-10 w-10 animate-spin rounded-full border-3 border-primary border-t-transparent" />
        <p className="text-text-secondary">{t('common.loading')}</p>
      </div>
    </div>
  );
}

function Layout({ children }: { children: React.ReactNode }) {
  return (
    <div className="min-h-screen bg-background text-text">
      <Header />
      <main className="pt-14 min-h-[calc(100vh-3.5rem)]">
        <div className="max-w-[1400px] mx-auto px-4 py-6">{children}</div>
      </main>
    </div>
  );
}

export default function App() {
  return (
    <AuthGate>
    <Layout>
      <Suspense fallback={<PageLoader />}>
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/scanners" element={<Scanners />} />
          <Route path="/scan/text" element={<ScanText />} />
          <Route path="/scan/url" element={<ScanUrl />} />
          <Route path="/scan/image" element={<ScanImage />} />
          <Route path="/scan/qr" element={<ScanQr />} />
          <Route path="/safety" element={<SafetyTools />} />
          <Route path="/history" element={<History />} />
          <Route path="/analytics" element={<Analytics />} />
          <Route path="/reports" element={<Reports />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    </Layout>
    </AuthGate>
  );
}
