/**
 * Cyber Shield AI — Exact color palette & theme tokens.
 *
 * Default theme is DARK. Light/Day mode is supported via the same token
 * contract, toggled by setting data-theme="light" on <html>.
 *
 * These values are the single source of truth for the CSS custom properties
 * declared in src/index.css. Keep them in sync.
 */

export type ThemeMode = 'dark' | 'light';

export const THEME_STORAGE_KEY = 'cs-theme';

export const PALETTE = {
  dark: {
    bg: '#101010',
    header: '#141414',
    card: '#191919',
    cardSecondary: '#202020',
    border: '#303030',
    primary: '#F47721',
    primarySecondary: '#FF963D',
    text: '#F5F5F5',
    textSecondary: '#A0A0A0',
    textMuted: '#707070',
    safe: '#39A86B',
    warning: '#DFA344',
    danger: '#D95353',
  },
  light: {
    bg: '#F4F8FF',
    header: '#FFFFFF',
    card: '#FFFFFF',
    cardSecondary: '#EEF3FB',
    border: '#D7E0EC',
    primary: '#F47721',
    primarySecondary: '#FF963D',
    text: '#1B1B1B',
    textSecondary: '#5B6572',
    textMuted: '#8A94A0',
    safe: '#2F9E63',
    warning: '#C98A2B',
    danger: '#C7403F',
  },
} as const;

export type PaletteToken = keyof typeof PALETTE.dark;

/** Read the persisted theme, defaulting to dark. */
export function getInitialTheme(): ThemeMode {
  try {
    const stored = localStorage.getItem(THEME_STORAGE_KEY);
    if (stored === 'light' || stored === 'dark') return stored;
  } catch {
    /* localStorage unavailable — fall through */
  }
  return 'dark';
}

/** Apply a theme to the document and persist it. */
export function applyTheme(mode: ThemeMode): void {
  const root = document.documentElement;
  root.setAttribute('data-theme', mode);
  root.style.colorScheme = mode;
  try {
    localStorage.setItem(THEME_STORAGE_KEY, mode);
  } catch {
    /* ignore persistence failure */
  }
}