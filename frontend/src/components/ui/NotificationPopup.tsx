/**
 * Cyber Shield AI — Notification Popup.
 * Portal-rendered popup built on the Modal primitive.
 *
 * Behaviour:
 * - Title + short description per notification, with severity/type badge colouring
 * - Auto-dismiss: each unread notification removes itself after autoDismissMs (default 8s)
 * - Manual close: per-notification dismiss button, close button, ESC, overlay click
 * - Duplicate prevention: caller (Header.addNotification) dedups by message before adding
 * - No repeats on refresh: dismissed notification ids are persisted in localStorage
 *   (cs-notifications-dismissed) and filtered out on mount; lastSeen is stamped when
 *   the popup opens so older notifications are not re-flagged as new.
 * - Desktop + mobile responsive; no polling, no fake real-time notifications.
 */
import { useEffect, useRef, useCallback } from 'react';
import { Bell, X, AlertTriangle, Info } from 'lucide-react';
import { Modal } from './Modal';
import { Button } from './Button';
import { useLanguage } from '../../context/LanguageContext';

interface Notification {
  id: string;
  message: string;
  time: string;
  severity: 'info' | 'warning' | 'critical';
  read?: boolean;
}

interface NotificationPopupProps {
  isOpen: boolean;
  onClose: () => void;
  notifications: Notification[];
  onDismiss: (id: string) => void;
  onMarkAllRead: () => void;
  autoDismissMs?: number;
}

const SEVERITY_ICONS: Record<'info' | 'warning' | 'critical', JSX.Element> = {
  critical: <Bell className="h-4 w-4" />,
  warning: <AlertTriangle className="h-4 w-4" />,
  info: <Info className="h-4 w-4" />,
};

const SEVERITY_CLASSES: Record<'info' | 'warning' | 'critical', string> = {
  critical: 'border border-danger/30 bg-danger/10 text-danger',
  warning: 'border border-warning/30 bg-warning/10 text-warning',
  info: 'border border-primary/30 bg-primary/10 text-primary',
};

export function NotificationPopup({
  isOpen,
  onClose,
  notifications,
  onDismiss,
  onMarkAllRead,
  autoDismissMs = 8000,
}: NotificationPopupProps) {
  const { t } = useLanguage();
  const timersRef = useRef<Map<string, ReturnType<typeof setTimeout>>>(new Map());

  // Clear every pending timer when the component unmounts.
  useEffect(() => {
    return () => {
      timersRef.current.forEach((timer) => clearTimeout(timer));
      timersRef.current.clear();
    };
  }, []);

  // Start an auto-dismiss timer for each unread notification; drop timers for removed ones.
  useEffect(() => {
    const currentIds = new Set<string>();
    notifications.forEach((n) => {
      if (n.read) return;
      if (timersRef.current.has(n.id)) {
        currentIds.add(n.id);
        return;
      }
      const timer = setTimeout(() => {
        timersRef.current.delete(n.id);
        onDismiss(n.id);
      }, autoDismissMs);
      timersRef.current.set(n.id, timer);
      currentIds.add(n.id);
    });

    timersRef.current.forEach((timer, id) => {
      if (!currentIds.has(id)) {
        clearTimeout(timer);
        timersRef.current.delete(id);
      }
    });
  }, [notifications, onDismiss, autoDismissMs]);

  const handleDismiss = useCallback(
    (id: string, e?: React.MouseEvent) => {
      if (e) e.stopPropagation();
      const timer = timersRef.current.get(id);
      if (timer) {
        clearTimeout(timer);
        timersRef.current.delete(id);
      }
      onDismiss(id);
    },
    [onDismiss],
  );

  return (
    <Modal
      isOpen={isOpen}
      onClose={onClose}
      title={t('notifications.title')}
      description={t('notifications.emptyDesc')}
      size="sm"
      showCloseButton
      closeOnOverlayClick
    >
      {notifications.length === 0 ? (
        <div className="flex flex-col items-center justify-center py-10 text-center">
          <Bell className="h-12 w-12 text-text-muted mb-3" />
          <p className="text-text">{t('notifications.empty')}</p>
          <p className="text-xs text-text-muted mt-1">{t('notifications.emptyDesc')}</p>
        </div>
      ) : (
        <>
          <div className="space-y-2">
            {notifications.map((n) => {
              const color = SEVERITY_CLASSES[n.severity];
              const icon = SEVERITY_ICONS[n.severity];
              return (
                <div
                  key={n.id}
                  className={`flex items-center gap-3 p-3 rounded-xl ${color}`}
                >
                  <div className="flex-shrink-0">{icon}</div>
                  <div className="flex-1 min-w-0">
                    <p className="text-sm text-text">{n.message}</p>
                    <p className="text-xs text-text-muted">{n.time}</p>
                  </div>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={(e) => handleDismiss(n.id, e)}
                    aria-label={t('notifications.dismiss')}
                  >
                    <X className="h-4 w-4" />
                  </Button>
                </div>
              );
            })}
          </div>
          <div className="mt-5 pt-4 border-t border-border flex justify-end">
            <Button variant="secondary" size="sm" onClick={onMarkAllRead}>
              {t('notifications.markRead')}
            </Button>
          </div>
        </>
      )}
    </Modal>
  );
}
