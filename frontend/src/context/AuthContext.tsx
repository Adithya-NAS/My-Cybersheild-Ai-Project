import { createContext, useContext, useEffect, useState, useCallback, useRef, type ReactNode, type FormEvent } from 'react';
import { api, ApiError, type AccountUser } from '../services/api';
import { useLanguage } from './LanguageContext';

type Locale = 'en' | 'kn' | 'hi';
const words = {
  en: {guestContinue:"Continue as guest",guestLabel:"Guest",guestHint:"Use all features without creating an account. Export your history and reports before leaving.",guestSession:"Your guest session lasts up to 12 hours. After sign-out or expiry, its history and reports cannot be recovered. New guest sessions start fresh.",login:'Sign in',register:'Create account',username:'Username',password:'Password',remember:'Keep me signed in for 30 days',hint:'Use 3–40 letters, numbers, dots, underscores or hyphens. Password: 12–128 characters.',newUser:'New here? Create an account',existing:'Already have an account? Sign in',checking:'Checking your session…',retry:'Retry',unavailable:'Local backend unavailable. Start Cyber Shield AI and retry.',signout:'Sign out',account:'Your account',sync:'History and reports are saved in the local server database. Sign in with this account in another browser to see them.',old:'Older anonymous scans and reports are preserved separately; they are not automatically assigned to your account.',current:'Current password',next:'New password',confirm:'Confirm new password',change:'Change password',mismatch:'The new passwords do not match.',relogin:'Changing your password signs out all sessions.',error:'Request failed. Check your details and try again.',invalid:'Incorrect username or password, or session ended.',taken:'Username unavailable or data changed. Refresh and try again.',limit:'Too many attempts. Wait one minute.',privacy:'Scan history is stored in your account on this computer. Browser appearance preferences stay on this browser.',storage:'Local account database',localPrefs:'Browser settings only',limitAccount:'Password recovery and account deletion are not available in this local edition.'},
  kn: {guestContinue:"ಅತಿಥಿಯಾಗಿ ಮುಂದುವರಿಯಿರಿ",guestLabel:"ಅತಿಥಿ",guestHint:"ಖಾತೆ ರಚಿಸದೆ ಎಲ್ಲಾ ಸೌಲಭ್ಯಗಳನ್ನು ಬಳಸಬಹುದು. ನಿರ್ಗಮಿಸುವ ಮೊದಲು ಇತಿಹಾಸ ಮತ್ತು ವರದಿಗಳನ್ನು ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ.",guestSession:"ಅತಿಥಿ ಸೆಷನ್ 12 ಗಂಟೆಗಳವರೆಗೆ ಲಭ್ಯವಿರುತ್ತದೆ. ಲಾಗ್ ಔಟ್ ಮಾಡಿದ ನಂತರ ಅಥವಾ ಸೆಷನ್ ಮುಗಿದ ನಂತರ ಇತಿಹಾಸ ಮತ್ತು ವರದಿಗಳನ್ನು ಮರುಪಡೆಯಲು ಸಾಧ್ಯವಿಲ್ಲ. ಹೊಸ ಅತಿಥಿ ಸೆಷನ್ ಪ್ರತ್ಯೇಕವಾಗಿರುತ್ತದೆ.",login:'ಲಾಗಿನ್ ಮಾಡಿ',register:'ಖಾತೆ ರಚಿಸಿ',username:'ಬಳಕೆದಾರ ಹೆಸರು',password:'ಗುಪ್ತಪದ',remember:'30 ದಿನಗಳವರೆಗೆ ಲಾಗಿನ್ ಉಳಿಸಿ',hint:'ಹೆಸರಿನಲ್ಲಿ 3–40 ಇಂಗ್ಲಿಷ್ ಅಕ್ಷರಗಳು, ಸಂಖ್ಯೆಗಳು, ಚುಕ್ಕೆ, ಅಂಡರ್‌ಸ್ಕೋರ್ ಅಥವಾ ಹೈಫನ್ ಬಳಸಿ. ಗುಪ್ತಪದ: 12–128 ಅಕ್ಷರಗಳು.',newUser:'ಹೊಸ ಬಳಕೆದಾರರೇ? ಖಾತೆ ರಚಿಸಿ',existing:'ಈಗಾಗಲೇ ಖಾತೆ ಇದೆಯೇ? ಲಾಗಿನ್ ಮಾಡಿ',checking:'ಲಾಗಿನ್ ಸ್ಥಿತಿಯನ್ನು ಪರಿಶೀಲಿಸಲಾಗುತ್ತಿದೆ…',retry:'ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ',unavailable:'ಸ್ಥಳೀಯ ಸರ್ವರ್ ಲಭ್ಯವಿಲ್ಲ. Cyber Shield AI ಪ್ರಾರಂಭಿಸಿ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.',signout:'ಲಾಗ್ ಔಟ್ ಮಾಡಿ',account:'ನಿಮ್ಮ ಖಾತೆ',sync:'ಇತಿಹಾಸ ಮತ್ತು ವರದಿಗಳನ್ನು ಸ್ಥಳೀಯ ಸರ್ವರ್ ಡೇಟಾಬೇಸ್‌ನಲ್ಲಿ ಉಳಿಸಲಾಗುತ್ತದೆ. ಇತರ ಬ್ರೌಸರ್‌ಗಳಲ್ಲಿ ಇದೇ ಖಾತೆಗೆ ಲಾಗಿನ್ ಮಾಡಿದರೆ ಅವು ಕಾಣಿಸುತ್ತವೆ.',old:'ಹಳೆಯ ಅನಾಮಧೇಯ ಸ್ಕ್ಯಾನ್‌ಗಳು ಮತ್ತು ವರದಿಗಳನ್ನು ಪ್ರತ್ಯೇಕವಾಗಿ ಉಳಿಸಲಾಗಿದೆ. ಅವುಗಳನ್ನು ಸ್ವಯಂಚಾಲಿತವಾಗಿ ಈ ಖಾತೆಗೆ ಸೇರಿಸುವುದಿಲ್ಲ.',current:'ಪ್ರಸ್ತುತ ಗುಪ್ತಪದ',next:'ಹೊಸ ಗುಪ್ತಪದ',confirm:'ಹೊಸ ಗುಪ್ತಪದವನ್ನು ದೃಢೀಕರಿಸಿ',change:'ಗುಪ್ತಪದ ಬದಲಾಯಿಸಿ',mismatch:'ಹೊಸ ಗುಪ್ತಪದಗಳು ಹೊಂದಿಕೆಯಾಗುತ್ತಿಲ್ಲ.',relogin:'ಗುಪ್ತಪದ ಬದಲಾಯಿಸಿದರೆ ಎಲ್ಲಾ ಸೆಷನ್‌ಗಳಿಂದ ಲಾಗ್ ಔಟ್ ಆಗುತ್ತದೆ.',error:'ವಿನಂತಿ ವಿಫಲವಾಗಿದೆ. ವಿವರಗಳನ್ನು ಪರಿಶೀಲಿಸಿ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.',invalid:'ಬಳಕೆದಾರ ಹೆಸರು ಅಥವಾ ಗುಪ್ತಪದ ತಪ್ಪಾಗಿದೆ, ಅಥವಾ ಸೆಷನ್ ಮುಗಿದಿದೆ.',taken:'ಬಳಕೆದಾರ ಹೆಸರು ಲಭ್ಯವಿಲ್ಲ ಅಥವಾ ಡೇಟಾ ಬದಲಾಗಿದೆ. ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.',limit:'ಹೆಚ್ಚಿನ ಪ್ರಯತ್ನಗಳು ನಡೆದಿವೆ. ಒಂದು ನಿಮಿಷ ಕಾಯಿರಿ.',privacy:'ಸ್ಕ್ಯಾನ್ ಇತಿಹಾಸವನ್ನು ಈ ಕಂಪ್ಯೂಟರಿನ ನಿಮ್ಮ ಖಾತೆಯಲ್ಲಿ ಉಳಿಸಲಾಗುತ್ತದೆ. ಬ್ರೌಸರ್ ವಿನ್ಯಾಸದ ಸೆಟ್ಟಿಂಗ್‌ಗಳು ಈ ಬ್ರೌಸರ್‌ನಲ್ಲೇ ಇರುತ್ತವೆ.',storage:'ಸ್ಥಳೀಯ ಖಾತೆಯ ಡೇಟಾಬೇಸ್',localPrefs:'ಈ ಬ್ರೌಸರ್‌ನ ಸೆಟ್ಟಿಂಗ್‌ಗಳು ಮಾತ್ರ',limitAccount:'ಈ ಸ್ಥಳೀಯ ಆವೃತ್ತಿಯಲ್ಲಿ ಗುಪ್ತಪದ ಮರುಪಡೆಯುವಿಕೆ ಮತ್ತು ಖಾತೆ ಅಳಿಸುವಿಕೆ ಲಭ್ಯವಿಲ್ಲ.'},
  hi: {guestContinue:"अतिथि के रूप में जारी रखें",guestLabel:"अतिथि",guestHint:"खाता बनाए बिना सभी सुविधाओं का उपयोग करें। जाने से पहले इतिहास और रिपोर्ट डाउनलोड करें।",guestSession:"अतिथि सत्र 12 घंटे तक उपलब्ध रहता है। लॉग आउट या सत्र समाप्त होने के बाद इतिहास और रिपोर्ट वापस नहीं मिलेंगी। नया अतिथि सत्र अलग होगा।",login:'लॉग इन करें',register:'खाता बनाएँ',username:'उपयोगकर्ता नाम',password:'पासवर्ड',remember:'30 दिन तक लॉग इन रखें',hint:'नाम में 3–40 अंग्रेज़ी अक्षर, अंक, बिंदु, अंडरस्कोर या हाइफ़न रखें। पासवर्ड: 12–128 अक्षर।',newUser:'नए उपयोगकर्ता? खाता बनाएँ',existing:'पहले से खाता है? लॉग इन करें',checking:'सत्र की जाँच हो रही है…',retry:'फिर कोशिश करें',unavailable:'स्थानीय सर्वर उपलब्ध नहीं है। Cyber Shield AI शुरू करें और फिर कोशिश करें।',signout:'लॉग आउट करें',account:'आपका खाता',sync:'इतिहास और रिपोर्ट स्थानीय सर्वर डेटाबेस में सुरक्षित हैं। दूसरे ब्राउज़र में इसी खाते से लॉग इन करें।',old:'पुराने अनाम स्कैन और रिपोर्ट अलग रखे गए हैं। वे इस खाते से अपने आप नहीं जुड़ेंगे।',current:'वर्तमान पासवर्ड',next:'नया पासवर्ड',confirm:'नए पासवर्ड की पुष्टि करें',change:'पासवर्ड बदलें',mismatch:'नए पासवर्ड मेल नहीं खाते।',relogin:'पासवर्ड बदलने पर सभी सत्रों से लॉग आउट हो जाएगा।',error:'अनुरोध विफल। विवरण जाँचकर फिर कोशिश करें।',invalid:'उपयोगकर्ता नाम या पासवर्ड गलत है, या सत्र समाप्त है।',taken:'नाम उपलब्ध नहीं है या डेटा बदल गया है। फिर कोशिश करें।',limit:'बहुत अधिक प्रयास। एक मिनट प्रतीक्षा करें।',privacy:'स्कैन इतिहास इस कंप्यूटर पर आपके खाते में रहता है। ब्राउज़र की रूप-सज्जा इसी ब्राउज़र में रहती है।',storage:'स्थानीय खाता डेटाबेस',localPrefs:'केवल इस ब्राउज़र की सेटिंग',limitAccount:'इस स्थानीय संस्करण में पासवर्ड पुनर्प्राप्ति और खाता हटाना उपलब्ध नहीं है।'},
};
type Key = keyof typeof words.en;
export function useAccountText() {
  const { language } = useLanguage();
  return (key: Key) => words[language as Locale]?.[key] ?? words.en[key];
}
function errorKey(err: unknown): Key {
  if (!(err instanceof ApiError)) return 'error';
  if (err.status === 0 || err.status >= 500) return 'unavailable';
  if (err.status === 401 || err.status === 403) return 'invalid';
  if (err.status === 409) return 'taken';
  if (err.status === 429) return 'limit';
  return 'error';
}
interface AccountContext {
  user: AccountUser;
  logout: () => Promise<void>;
  changePassword: (current: string, next: string) => Promise<void>;
}
const AuthContext = createContext<AccountContext | undefined>(undefined);
export function useAuth() {
  const value = useContext(AuthContext);
  if (!value) throw new Error('Account required');
  return value;
}

const SESSION_EVENT = 'cs-account-session-changed';
function broadcast() {
  try { localStorage.setItem(SESSION_EVENT, crypto.randomUUID()); } catch { /* other tabs still revalidate on focus */ }
}
const inputStyle = 'w-full rounded-lg border border-border bg-background text-text px-3 py-3 outline-none focus:border-primary';
export function AuthGate({ children }: { children: ReactNode }) {
  const w = useAccountText();
  const { language, setLanguage, languages } = useLanguage();
  const [user, setUser] = useState<AccountUser | null>(null);
  const [checking, setChecking] = useState(true);
  const [unavailable, setUnavailable] = useState(false);
  const [register, setRegister] = useState(false);
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [remember, setRemember] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Key | null>(null);
  const epoch = useRef(0);
  const updatingSession = useRef(false);
  const adopt = useCallback((value: AccountUser | null) => {
    api.setAccount(value?.id ?? null);
    setUser(value);
  }, []);
  const check = useCallback(async () => {
    if (updatingSession.current) return;
    const requestEpoch = ++epoch.current;
    try {
      const me = await api.getAccount();
      if (requestEpoch === epoch.current) { adopt(me); setUnavailable(false); }
    } catch (err) {
      if (requestEpoch === epoch.current) {
        adopt(null);
        setUnavailable(!(err instanceof ApiError && err.status === 401));
      }
    } finally { if (requestEpoch === epoch.current) setChecking(false); }
  }, [adopt]);
  useEffect(() => {
    void check();
    const refresh = () => { void check(); };
    const expired = () => { if (!updatingSession.current) { adopt(null); setUnavailable(false); void check(); } };
    const storage = (event: StorageEvent) => {
      if (event.key === SESSION_EVENT && !updatingSession.current) { adopt(null); setChecking(true); void check(); }
    };
    window.addEventListener('focus', refresh);
    window.addEventListener('storage', storage);
    window.addEventListener('cs-auth-expired', expired);
    const timer = window.setInterval(() => { if (!document.hidden) void check(); }, 30000);
    return () => {
      window.removeEventListener('focus', refresh);
      window.removeEventListener('storage', storage);
      window.removeEventListener('cs-auth-expired', expired);
      window.clearInterval(timer);
    };
  }, [adopt, check]);
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (busy || updatingSession.current) return;
    updatingSession.current = true; ++epoch.current;
    setBusy(true); setError(null);
    try {
      const value = await api.signIn(username, password, remember, register);
      adopt(value); setUnavailable(false); setUsername(''); broadcast();
    } catch (err) { setError(errorKey(err)); } finally { updatingSession.current = false; setPassword(''); setBusy(false); setChecking(false); }
  };
  const guest = async () => {
    if (busy || updatingSession.current) return;
    updatingSession.current = true; ++epoch.current;
    setBusy(true); setError(null);
    try {
      const value = await api.signInGuest();
      adopt(value); setUnavailable(false); setUsername(''); broadcast();
    } catch (err) { setError(errorKey(err)); }
    finally { updatingSession.current = false; setPassword(''); setBusy(false); setChecking(false); }
  };
  const logout = async () => {
    if (updatingSession.current) return;
    updatingSession.current = true; ++epoch.current;
    try { await api.signOut(); adopt(null); setError(null); broadcast(); }
    finally { updatingSession.current = false; }
  };
  const changePassword = async (current: string, next: string) => {
    if (updatingSession.current) return;
    updatingSession.current = true; ++epoch.current;
    try { await api.changeAccountPassword(current, next); adopt(null); setError(null); broadcast(); }
    finally { updatingSession.current = false; }
  };
  if (user && !checking) return <AuthContext.Provider key={user.id} value={{user, logout, changePassword}}>{children}</AuthContext.Provider>;
  return (
    <main className="min-h-screen bg-background text-text flex items-center justify-center p-5">
      <section className="w-full max-w-md rounded-2xl border border-border bg-card p-7 shadow-card">
        <div className="flex items-center justify-between gap-3 mb-6">
          <h1 className="text-lg font-semibold">Cyber Shield AI</h1>
          <select aria-label="Language" className="rounded-lg border border-border bg-background px-2 py-2" value={language} onChange={e => setLanguage(e.target.value as Locale)}>
            {languages.map(l => <option key={l.code} value={l.code}>{String(l.code).toUpperCase()}</option>)}
          </select>
        </div>
        {checking ? <p role="status">{w('checking')}</p> : unavailable ?
          <div className="space-y-4"><p role="alert">{w('unavailable')}</p><button className="bg-primary rounded-lg px-4 py-2 text-white" onClick={()=>{setChecking(true);void check();}}>{w('retry')}</button></div> :
          <form onSubmit={submit} className="space-y-4">
            <h2 className="text-2xl font-bold">{w(register ? 'register' : 'login')}</h2>
            <label className="block space-y-1"><span className="text-sm">{w('username')}</span><input required name="username" autoComplete="username" className={inputStyle} value={username} onChange={e=>setUsername(e.target.value)} minLength={3} maxLength={40} /></label>
            <label className="block space-y-1"><span className="text-sm">{w('password')}</span><input required name="password" autoComplete={register?'new-password':'current-password'} type="password" className={inputStyle} value={password} onChange={e=>setPassword(e.target.value)} minLength={12} maxLength={128}/></label>
            {register && <p className="text-xs text-text-secondary">{w('hint')}</p>}
            <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={remember} onChange={e=>setRemember(e.target.checked)} />{w('remember')}</label>
            {error && <p role="alert" className="text-danger text-sm">{w(error)}</p>}
            <button type="submit" disabled={busy} className="w-full bg-primary text-white font-semibold py-3 rounded-lg disabled:opacity-50">{busy ? w('checking') : w(register?'register':'login')}</button>
            <button type="button" disabled={busy} className="w-full rounded-lg border border-primary text-primary font-semibold py-3 hover:bg-primary/10 disabled:opacity-50" onClick={()=>void guest()}>{w('guestContinue')}</button>
            <p className="text-xs text-text-secondary">{w('guestHint')}</p>
            <button type="button" disabled={busy} className="text-sm text-primary" onClick={()=>{setRegister(v=>!v);setPassword('');setError(null);}}>{w(register?'existing':'newUser')}</button>
            {register && <p className="text-xs text-text-muted">{w('old')}</p>}
          </form>}
      </section>
    </main>
  );
}

export function AccountPanel() {
  const { user, logout, changePassword } = useAuth();
  const w = useAccountText();
  const [current, setCurrent] = useState('');
  const [next, setNext] = useState('');
  const [confirm, setConfirm] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Key | null>(null);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (busy) return;
    if (next !== confirm) { setError('mismatch'); return; }
    setBusy(true); setError(null);
    try { await changePassword(current,next); } catch(err) { setError(errorKey(err)); }
    finally {setCurrent('');setNext('');setConfirm('');setBusy(false);}
  };
  return <div className="space-y-5">
    <div className="rounded-xl border border-border bg-card p-6 space-y-3">
      <h3 className="font-semibold">{w('account')}</h3>
      <p className="text-lg font-medium text-primary break-all">{user.is_guest ? w('guestLabel') : user.username}</p>
      <p className="text-sm text-text-secondary">{w(user.is_guest ? 'guestSession' : 'sync')}</p>
      {!user.is_guest && <p className="text-xs text-text-muted">{w('old')}</p>}
      <button type="button" className="rounded-lg border border-border px-4 py-2 text-danger" onClick={()=>{void logout().catch(err=>setError(errorKey(err)));}}>{w('signout')}</button>
    </div>
    {!user.is_guest && <form className="rounded-xl border border-border bg-card p-6 space-y-3" onSubmit={submit}>
      <h3 className="font-semibold">{w('change')}</h3>
      <label className="block text-sm space-y-1"><span>{w('current')}</span><input type="password" autoComplete="current-password" required minLength={12} maxLength={128} value={current} onChange={e=>setCurrent(e.target.value)} className={inputStyle}/></label>
      <label className="block text-sm space-y-1"><span>{w('next')}</span><input type="password" autoComplete="new-password" required minLength={12} maxLength={128} value={next} onChange={e=>setNext(e.target.value)} className={inputStyle}/></label>
      <label className="block text-sm space-y-1"><span>{w('confirm')}</span><input type="password" autoComplete="new-password" required minLength={12} maxLength={128} value={confirm} onChange={e=>setConfirm(e.target.value)} className={inputStyle}/></label>
      <p className="text-xs text-text-muted">{w('relogin')}</p>
      <button type="submit" disabled={busy} className="bg-primary text-white rounded-lg px-4 py-2">{w('change')}</button>
    </form>}
    {error && <p role="alert" className="text-danger">{w(error)}</p>}
    {!user.is_guest && <p className="text-xs text-text-muted">{w('limitAccount')}</p>}
  </div>;
}
