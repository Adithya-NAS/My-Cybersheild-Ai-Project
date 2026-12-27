/**
 * Cyber Shield AI — Scanners Hub Page.
 * Entry point for all 4 scanner types.
 */
import { Shield, Search, Image, QrCode, ArrowRight, CheckCircle, AlertCircle, XCircle } from 'lucide-react';
import { useLanguage } from '../context/LanguageContext';
import { Card } from '../components/ui';
import { Button } from '../components/ui';
import { Link } from 'react-router-dom';

const SCANNERS = [
  {
    path: '/scan/text',
    icon: Search,
    titleKey: 'scanner.text.title',
    descKey: 'scanner.text.desc',
    longDescKey: 'scanner.text.longDesc',
    features: ['scanner.text.feature1', 'scanner.text.feature2', 'scanner.text.feature3'],
    color: 'primary',
    gradient: 'from-primary to-primary/80',
  },
  {
    path: '/scan/url',
    icon: Search,
    titleKey: 'scanner.url.title',
    descKey: 'scanner.url.desc',
    longDescKey: 'scanner.url.longDesc',
    features: ['scanner.url.feature1', 'scanner.url.feature2', 'scanner.url.feature3'],
    color: 'primary',
    gradient: 'from-primary to-primary/80',
  },
  {
    path: '/scan/image',
    icon: Image,
    titleKey: 'scanner.image.title',
    descKey: 'scanner.image.desc',
    longDescKey: 'scanner.image.longDesc',
    features: ['scanner.image.feature1', 'scanner.image.feature2', 'scanner.image.feature3'],
    color: 'primary',
    gradient: 'from-primary to-primary/80',
  },
  {
    path: '/scan/qr',
    icon: QrCode,
    titleKey: 'scanner.qr.title',
    descKey: 'scanner.qr.desc',
    longDescKey: 'scanner.qr.longDesc',
    features: ['scanner.qr.feature1', 'scanner.qr.feature2', 'scanner.qr.feature3'],
    color: 'primary',
    gradient: 'from-primary to-primary/80',
  },
];

const VERDICTS = [
  { key: 'safe', icon: CheckCircle, color: 'text-safe', bg: 'bg-safe/10' },
  { key: 'suspicious', icon: AlertCircle, color: 'text-warning', bg: 'bg-warning/10' },
  { key: 'high_risk', icon: XCircle, color: 'text-danger', bg: 'bg-danger/10' },
];

export function Scanners() {
  const { t } = useLanguage();

  return (
    <div className="space-y-8">
      {/* Hero Section */}
      <div className="relative overflow-hidden rounded-2xl bg-gradient-to-br from-primary/10 via-card to-card border border-border p-8 sm:p-12">
        <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_center,_var(--color-primary)_0%,_transparent_70%)] opacity-20" />
        <div className="relative max-w-3xl">
          <Shield className="h-12 w-12 text-primary mb-4" strokeWidth={2} />
          <h1 className="text-3xl sm:text-4xl font-bold text-text mb-3">{t('scanners.heroTitle')}</h1>
          <p className="text-lg text-text-secondary mb-6">{t('scanners.heroDesc')}</p>
          <div className="flex flex-wrap gap-2">
            {VERDICTS.map((v) => {
              const Icon = v.icon;
              return (
                <span key={v.key} className={`flex items-center gap-1.5 px-3 py-1.5 rounded-pill text-sm ${v.bg} ${v.color}`}>
                  <Icon className="h-4 w-4" />
                  {t(`verdict.${v.key}`)}
                </span>
              );
            })}
          </div>
        </div>
      </div>

      {/* Scanner Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {SCANNERS.map((scanner) => {
          const Icon = scanner.icon;
          return (
            <Link key={scanner.path} to={scanner.path} className="block">
              <Card className="p-6 h-full hover:border-primary/50 transition-colors group">
                <div className="flex items-start gap-4">
                  <div className={`h-14 w-14 rounded-xl flex items-center justify-center flex-shrink-0 bg-gradient-to-br ${scanner.gradient}`}>
                    <Icon className="h-7 w-7 text-white" strokeWidth={2} />
                  </div>
                  <div className="flex-1 min-w-0">
                    <h3 className="text-lg font-semibold text-text group-hover:text-primary transition-colors">
                      {t(scanner.titleKey)}
                    </h3>
                    <p className="text-text-secondary mt-1.5 mb-4">{t(scanner.descKey)}</p>
                    <div className="space-y-1.5">
                      {scanner.features.map((feature, i) => (
                        <div key={i} className="flex items-center gap-2 text-sm text-text-secondary">
                          <span className="h-1.5 w-1.5 rounded-full bg-primary" />
                          {t(feature)}
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
                <div className="mt-6 pt-4 border-t border-border flex items-center justify-between">
                  <span className="text-sm text-text-secondary">{t('action.startScan')}</span>
                  <Button variant="ghost" size="sm" className="group-hover:bg-primary/10 transition-colors">
                    <ArrowRight className="h-4 w-4" />
                  </Button>
                </div>
              </Card>
            </Link>
          );
        })}
      </div>

      {/* How it works */}
      <Card className="p-6">
        <h2 className="text-xl font-semibold text-text mb-6">{t('scanners.howItWorks')}</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {[
            { icon: Shield, step: 'scanners.step1.title', desc: 'scanners.step1.desc' },
            { icon: Search, step: 'scanners.step2.title', desc: 'scanners.step2.desc' },
            { icon: CheckCircle, step: 'scanners.step3.title', desc: 'scanners.step3.desc' },
          ].map((item, i) => {
            const Icon = item.icon;
            return (
              <div key={i} className="flex gap-4">
                <div className="h-12 w-12 rounded-xl bg-primary/10 flex items-center justify-center flex-shrink-0">
                  <Icon className="h-6 w-6 text-primary" strokeWidth={2} />
                </div>
                <div>
                  <p className="font-medium text-text">{t(item.step)}</p>
                  <p className="text-sm text-text-secondary mt-1">{t(item.desc)}</p>
                </div>
              </div>
            );
          })}
        </div>
      </Card>
    </div>
  );
}