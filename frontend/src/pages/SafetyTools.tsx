import { useState } from 'react';
import { Clipboard, WifiOff, AlertTriangle, Link2, GraduationCap, Shield, Brain, Building2, IndianRupee, Globe, Route, Phone, Loader2 } from 'lucide-react';
import { Card } from '../components/ui';
import { Button } from '../components/ui';
import { Tabs, TabsList, TabsTrigger, TabsContent } from '../components/ui/Tabs';
import { api } from '../services/api';

// ---------- helpers ----------
function analyzeText(text: string): { suspicious: boolean; reasons: string[] } {
  const reasons: string[] = [];
  const lower = text.toLowerCase();
  if (/otp|one time password/i.test(lower)) reasons.push('Requests OTP (never share OTP)');
  if (/pin|upi pin/i.test(lower)) reasons.push('Requests UPI PIN (never share)');
  if (/bank|account blocked|kyc|verify account/i.test(lower)) reasons.push('Bank impersonation language');
  if (/won|prize|lottery|claim/i.test(lower)) reasons.push('Prize/lottery lure');
  if (/click|http|bit\.ly|tinyurl/i.test(lower)) reasons.push('Contains link');
  if (/urgent|immediately|within \d+ (hours|minutes)/i.test(lower)) reasons.push('Urgency pressure');
  return { suspicious: reasons.length > 0, reasons };
}

// ---------- existing Phase 1 components (unchanged) ----------
function ClipboardScanner() {
  const [text, setText] = useState('');
  const [result, setResult] = useState<string | null>(null);
  const readClipboard = async () => {
    try {
      const t = await navigator.clipboard.readText();
      setText(t);
      analyze(t);
    } catch {
      setResult('Clipboard access denied or unavailable. Paste manually.');
    }
  };
  const analyze = (v: string) => {
    const { suspicious, reasons } = analyzeText(v);
    setResult((suspicious ? 'SUSPICIOUS: ' : 'SAFE: ') + (reasons.length ? reasons.join('; ') : 'no obvious scam indicators.'));
  };
  return (
    <Card className="p-6 space-y-4">
      <p className="text-text-secondary text-sm">User-triggered only. We never monitor your clipboard automatically.</p>
      <div className="flex gap-3 flex-wrap">
        <Button onClick={readClipboard}><Clipboard className="h-4 w-4 mr-2" />Read Clipboard</Button>
        <Button variant="secondary" onClick={() => analyze(text)}>Analyze</Button>
      </div>
      <textarea value={text} onChange={(e) => setText(e.target.value)} rows={4} className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text" />
      {result && <p className="text-sm font-medium text-text">{result}</p>}
    </Card>
  );
}

function OfflineScanner() {
  const [text, setText] = useState('');
  const [result, setResult] = useState<string | null>(null);
  const scan = () => {
    const { suspicious, reasons } = analyzeText(text);
    setResult((suspicious ? 'SUSPICIOUS (offline rules): ' : 'SAFE (offline rules): ') + (reasons.length ? reasons.join('; ') : 'no obvious scam indicators.') + ' — Online threat intelligence unavailable in offline mode.');
  };
  return (
    <Card className="p-6 space-y-4">
      <p className="text-warning text-sm flex items-center gap-2"><WifiOff className="h-4 w-4" />Offline mode: only local rule-based checks. Online threat intel unavailable.</p>
      <textarea value={text} onChange={(e) => setText(e.target.value)} rows={4} className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text" />
      <Button onClick={scan}>Scan Offline</Button>
      {result && <p className="text-sm font-medium text-text">{result}</p>}
    </Card>
  );
}

function EmergencyResponse() {
  const items = [
    { t: 'Clicked a suspicious link', a: 'Disconnect internet, change passwords, scan device, report at cybercrime.gov.in' },
    { t: 'Shared OTP', a: 'Immediately call bank, block card/UPI, change PIN, file complaint' },
    { t: 'Revealed UPI PIN', a: 'Block UPI, reset PIN, monitor transactions, report fraud' },
    { t: 'Entered banking credentials', a: 'Change password, enable 2FA, contact bank, monitor account' },
    { t: 'Installed suspicious app', a: 'Uninstall, revoke permissions, scan device, check data leakage' },
  ];
  return (
    <Card className="p-6 space-y-3">
      {items.map((i) => (
        <div key={i.t} className="border border-border rounded-xl p-4">
          <p className="font-semibold text-text flex items-center gap-2"><AlertTriangle className="h-4 w-4 text-danger" />{i.t}</p>
          <p className="text-sm text-text-secondary mt-1">{i.a}</p>
        </div>
      ))}
      <p className="text-xs text-text-muted">Report: cybercrime.gov.in | Helpline: 1930</p>
    </Card>
  );
}

function SafeLinkPreview() {
  const [url, setUrl] = useState('');
  const [info, setInfo] = useState<string | null>(null);
  const preview = () => {
    try {
      const u = new URL(url);
      const suspicious = /phish|login|verify|bank|bit\.ly/i.test(url);
      setInfo(`Host: ${u.hostname}\nPath: ${u.pathname}\nProtocol: ${u.protocol}\nRisk: ${suspicious ? 'SUSPICIOUS' : 'Likely safe'}\n(Not opened automatically)`);
    } catch {
      setInfo('Invalid URL');
    }
  };
  return (
    <Card className="p-6 space-y-4">
      <input value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://..." className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text" />
      <Button onClick={preview}><Link2 className="h-4 w-4 mr-2" />Preview (no auto-open)</Button>
      {info && <pre className="text-sm text-text-secondary whitespace-pre-wrap bg-card border border-border rounded-xl p-4">{info}</pre>}
    </Card>
  );
}

const QUIZ = [
  { q: 'A message says you won a lottery and asks for bank details. What do you do?', opts: ['Share details', 'Ignore & report', 'Click link'], ans: 1 },
  { q: 'A caller asks for your OTP. Should you share?', opts: ['Yes if bank', 'Never', 'Only once'], ans: 1 },
  { q: 'Suspicious link best action?', opts: ['Open to check', 'Delete/ignore', 'Forward to friends'], ans: 1 },
];

function ScamQuiz() {
  const [i, setI] = useState(0);
  const [score, setScore] = useState(0);
  const [done, setDone] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);
  const answer = (idx: number) => {
    setPicked(idx);
    if (idx === QUIZ[i].ans) setScore((s) => s + 1);
    setTimeout(() => {
      setPicked(null);
      if (i + 1 < QUIZ.length) setI(i + 1);
      else setDone(true);
    }, 800);
  };
  if (done) return <Card className="p-6 text-center"><p className="text-text text-lg">Score: {score}/{QUIZ.length}</p><Button onClick={() => { setI(0); setScore(0); setDone(false); }} className="mt-3">Restart</Button></Card>;
  const q = QUIZ[i];
  return (
    <Card className="p-6 space-y-4">
      <p className="text-text font-medium">{q.q}</p>
      <div className="space-y-2">
        {q.opts.map((o, idx) => (
          <button key={o} onClick={() => answer(idx)} disabled={picked !== null} className={`w-full text-left px-4 py-3 rounded-xl border ${picked === idx ? (idx === q.ans ? 'border-safe text-safe' : 'border-danger text-danger') : 'border-border text-text-secondary hover:border-primary'}`}>
            {o}
          </button>
        ))}
      </div>
      <p className="text-xs text-text-muted">Question {i + 1}/{QUIZ.length}</p>
    </Card>
  );
}

// ---------- Phase 2: AI Scam Explainer ----------
function AiScamExplainer() {
  const [text, setText] = useState('');
  const [out, setOut] = useState<string | null>(null);
  const explain = () => {
    const { suspicious, reasons } = analyzeText(text);
    const en = suspicious
      ? `This content is suspicious because: ${reasons.join(', ')}. Do not share OTP/PIN or click unknown links.`
      : 'No obvious scam indicators found. Still verify sender identity.';
    const kn = suspicious
      ? `ಈ ಸಂದೇಶವು ಅನುಮಾನಾಸ್ಪದವಾಗಿದೆ: ${reasons.join(', ')}. OTP/PIN ಹಂಚಿಕೊಳ್ಳಬೇಡಿ.`
      : 'ವಂಚನೆಯ ಸ್ಪಷ್ಟ ಸೂಚನೆಗಳು ಕಂಡುಬಂದಿಲ್ಲ. ಕಳುಹಿಸಿದವರನ್ನು ಪರಿಶೀಲಿಸಿ.';
    setOut(`EN: ${en}\nKN: ${kn}`);
  };
  return (
    <Card className="p-6 space-y-4">
      <textarea value={text} onChange={(e) => setText(e.target.value)} rows={4} className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text" placeholder="Paste message/URL..." />
      <Button onClick={explain}><Brain className="h-4 w-4 mr-2" />Explain</Button>
      {out && <pre className="text-sm text-text-secondary whitespace-pre-wrap bg-card border border-border rounded-xl p-4">{out}</pre>}
    </Card>
  );
}

// ---------- Phase 2: Bank Impersonation Detector ----------
function BankImpersonationDetector() {
  const [text, setText] = useState('');
  const [out, setOut] = useState<string | null>(null);
  const detect = () => {
    const lower = text.toLowerCase();
    const hits: string[] = [];
    if (/bank|sbi|hdfc|icici|axis|kotak/i.test(lower)) hits.push('Bank name mentioned');
    if (/otp|pin|password|cvv/i.test(lower)) hits.push('Requests sensitive credentials');
    if (/blocked|suspended|kyc|verify/i.test(lower)) hits.push('Account threat/verification lure');
    if (/click|link|http/i.test(lower)) hits.push('Contains link');
    const risk = hits.length >= 2 ? 'HIGH RISK' : hits.length === 1 ? 'SUSPICIOUS' : 'SAFE';
    setOut(`Indicators (not confirmed fraud): ${hits.join(', ') || 'none'}\nRisk: ${risk}`);
  };
  return (
    <Card className="p-6 space-y-4">
      <textarea value={text} onChange={(e) => setText(e.target.value)} rows={4} className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text" placeholder="Paste banking message..." />
      <Button onClick={detect}><Building2 className="h-4 w-4 mr-2" />Detect</Button>
      {out && <pre className="text-sm text-text-secondary whitespace-pre-wrap bg-card border border-border rounded-xl p-4">{out}</pre>}
      <p className="text-xs text-text-muted">Indicators only; not confirmed fraud.</p>
    </Card>
  );
}

// ---------- Phase 2: UPI Payment Safety Checker ----------
function UpiSafetyChecker() {
  const [input, setInput] = useState('');
  const [out, setOut] = useState<string | null>(null);
  const check = () => {
    let upiId = '', payee = '', amount = '', note = '';
    const trimmed = input.trim();
    if (/^upi:\/\//i.test(trimmed)) {
      try {
        const u = new URL(trimmed.replace(/^upi:\/\//i, 'http://'));
        const p = new URLSearchParams(u.search);
        upiId = p.get('pa') || '';
        payee = p.get('pn') || '';
        amount = p.get('am') || '';
        note = p.get('tn') || '';
      } catch { /* ignore */ }
    } else {
      const m = trimmed.match(/[\w.\-]+@[\w]+/);
      if (m) upiId = m[0];
    }
    const suspicious = /lottery|prize|won|urgent|refund/i.test(input);
    const lines = [
      `UPI ID: ${upiId || 'N/A'}`,
      `Payee: ${payee || 'N/A'}`,
      `Amount: ${amount || 'N/A'}`,
      `Note: ${note || 'N/A'}`,
      `Risk: ${suspicious ? 'SUSPICIOUS' : 'SAFE'}`,
      'We never initiate payments or request UPI PIN.',
    ];
    setOut(lines.join('\n'));
  };
  return (
    <Card className="p-6 space-y-4">
      <textarea value={input} onChange={(e) => setInput(e.target.value)} rows={4} className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text" placeholder="Paste UPI link or QR data..." />
      <Button onClick={check}><IndianRupee className="h-4 w-4 mr-2" />Check</Button>
      {out && <pre className="text-sm text-text-secondary whitespace-pre-wrap bg-card border border-border rounded-xl p-4">{out}</pre>}
    </Card>
  );
}

// ---------- Phase 3: Fake Website Detector ----------
function FakeWebsiteDetector() {
  const [url, setUrl] = useState('');
  const [out, setOut] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const detect = async () => {
    let host = '';
    try { host = new URL(url).hostname.toLowerCase(); } catch { setOut('Invalid URL'); return; }
    setLoading(true);
    setOut(null);
    try {
      const res = await api.domainAnalysis(url);
      const indicators = res.indicators.length ? res.indicators.join('\n') : 'none';
      const clientIndicators: string[] = [];
      if (/[0-9]/.test(host) && /(bank|google|amazon|paypal)/i.test(host)) clientIndicators.push('Digit substitution in brand name');
      if (host.includes('xn--')) clientIndicators.push('Punycode domain (possible homograph)');
      if (!/^https:/.test(url)) clientIndicators.push('No HTTPS');
      if (/login|verify|secure|account/i.test(url)) clientIndicators.push('Credential-themed path');
      if (host.split('.').length > 4) clientIndicators.push('Excessive subdomains');
      setOut(`Host: ${host}\nBackend indicators:\n${indicators}\n\nClient-side indicators:\n${clientIndicators.join('\n') || 'none'}\n\nRisk: ${res.risk}\nConfirmed phishing: ${res.confirmed_phishing}\nNote: ${res.note}`);
    } catch (e) {
      setOut('Error calling backend. Using offline analysis.');
      const indicators: string[] = [];
      if (/[0-9]/.test(host) && /(bank|google|amazon|paypal)/i.test(host)) indicators.push('Digit substitution in brand name');
      if (host.includes('xn--')) indicators.push('Punycode domain (possible homograph)');
      if (!/^https:/.test(url)) indicators.push('No HTTPS');
      if (/login|verify|secure|account/i.test(url)) indicators.push('Credential-themed path');
      if (host.split('.').length > 4) indicators.push('Excessive subdomains');
      const risk = indicators.length >= 3 ? 'HIGH RISK' : indicators.length >= 1 ? 'SUSPICIOUS' : 'SAFE';
      setOut(`Host: ${host}\nIndicators (not confirmed phishing): ${indicators.join(', ') || 'none'}\nRisk: ${risk}\nNote: Indicators only, not confirmed phishing.`);
    } finally {
      setLoading(false);
    }
  };
  return (
    <Card className="p-6 space-y-4">
      <input value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://..." className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text" />
      <Button onClick={detect} disabled={loading}><Globe className="h-4 w-4 mr-2" />{loading ? <><Loader2 className="h-4 w-4 animate-spin mr-2" />Scanning...</> : 'Detect'}</Button>
      {out && <pre className="text-sm text-text-secondary whitespace-pre-wrap bg-card border border-border rounded-xl p-4">{out}</pre>}
    </Card>
  );
}

// ---------- Phase 3: URL Redirect Tracker ----------
function UrlRedirectTracker() {
  const [url, setUrl] = useState('');
  const [out, setOut] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const track = async () => {
    // SSRF protection: block private/internal IPs and localhost (client-side pre-check)
    let parsed: URL;
    try { parsed = new URL(url); } catch { setOut('Invalid URL'); return; }
    const host = parsed.hostname.toLowerCase();
    const blocked = /^(localhost|127\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|169\.254\.|0\.0\.0\.0|\[::1\])/.test(host);
    if (blocked) { setOut('Blocked: private/internal address (SSRF protection).'); return; }
    setLoading(true);
    setOut(null);
    try {
      const res = await api.trackRedirects(url);
      const chainLines = res.chain.map((r, i) => `${i + 1}. ${r.from} -> ${r.to} (${r.status}, ${r.status_code || 'N/A'})`).join('\n');
      setOut(`Start: ${res.start_url}\nFinal: ${res.final_url}\nBlocked: ${res.blocked}\nAuto-opened: ${res.auto_opened}\n\nRedirect Chain:\n${chainLines || '(none)'}\n\nNote: ${res.note}`);
    } catch (e) {
      setOut('Error calling backend. Client-side redirect following disabled for safety.\nRedirect chain inspection requires backend proxy with SSRF protection.\nNever auto-opened.');
    } finally {
      setLoading(false);
    }
  };
  return (
    <Card className="p-6 space-y-4">
      <input value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://..." className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text" />
      <Button onClick={track} disabled={loading}><Route className="h-4 w-4 mr-2" />{loading ? <><Loader2 className="h-4 w-4 animate-spin mr-2" />Tracking...</> : 'Track Redirects'}</Button>
      {out && <pre className="text-sm text-text-secondary whitespace-pre-wrap bg-card border border-border rounded-xl p-4">{out}</pre>}
      <p className="text-xs text-text-muted">SSRF-protected. No auto-open.</p>
    </Card>
  );
}

// ---------- Phase 3: Phone Number Reputation Checker ----------
function PhoneNumberChecker() {
  const [phone, setPhone] = useState('');
  const [out, setOut] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const check = async () => {
    const trimmed = phone.trim();
    // Indian mobile formats: +91XXXXXXXXXX or 10-digit starting 6-9
    const indian = /^(\+91|91)?[6-9]\d{9}$/.test(trimmed.replace(/\s|-/g, ''));
    if (!indian) { setOut('Invalid or unsupported number format. Use +91XXXXXXXXXX.'); return; }
    setLoading(true);
    setOut(null);
    try {
      const res = await api.phoneReputation(phone);
      const lines = [
        `Number: ${res.phone}`,
        `Valid format: ${res.valid}`,
        `Provider configured: ${res.provider_configured ?? 'unknown'}`,
        `Message: ${res.message}`,
      ];
      if (res.limitation) lines.push(`Limitation: ${res.limitation}`);
      setOut(lines.join('\n'));
    } catch (e) {
      const normalized = trimmed.replace(/\s|-/g, '');
      setOut(`Number: ${normalized}\nReputation source: none configured (backend unavailable).\nNo verified spam reports available.\nLimitation: Cannot label fraudulent without sufficient evidence.\nUser reports ≠ verified evidence.`);
    } finally {
      setLoading(false);
    }
  };
  return (
    <Card className="p-6 space-y-4">
      <input value={phone} onChange={(e) => setPhone(e.target.value)} placeholder="+91XXXXXXXXXX" className="w-full px-4 py-3 bg-card border border-border rounded-xl text-text" />
      <Button onClick={check} disabled={loading}><Phone className="h-4 w-4 mr-2" />{loading ? <><Loader2 className="h-4 w-4 animate-spin mr-2" />Checking...</> : 'Check Reputation'}</Button>
      {out && <pre className="text-sm text-text-secondary whitespace-pre-wrap bg-card border border-border rounded-xl p-4">{out}</pre>}
    </Card>
  );
}

export function SafetyTools() {
  const [tab, setTab] = useState('clipboard');
  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="flex items-center gap-3">
        <Shield className="h-7 w-7 text-primary" />
        <h1 className="text-2xl font-bold text-text">Safety Tools</h1>
      </div>
      <Tabs value={tab} onValueChange={setTab} className="w-full">
        <TabsList className="grid w-full grid-cols-4 md:grid-cols-11">
          <TabsTrigger value="clipboard"><Clipboard className="h-4 w-4 mr-1" />Clipboard</TabsTrigger>
          <TabsTrigger value="offline"><WifiOff className="h-4 w-4 mr-1" />Offline</TabsTrigger>
          <TabsTrigger value="emergency"><AlertTriangle className="h-4 w-4 mr-1" />Emergency</TabsTrigger>
          <TabsTrigger value="link"><Link2 className="h-4 w-4 mr-1" />Link</TabsTrigger>
          <TabsTrigger value="quiz"><GraduationCap className="h-4 w-4 mr-1" />Quiz</TabsTrigger>
          <TabsTrigger value="ai"><Brain className="h-4 w-4 mr-1" />AI Explain</TabsTrigger>
          <TabsTrigger value="bank"><Building2 className="h-4 w-4 mr-1" />Bank</TabsTrigger>
          <TabsTrigger value="upi"><IndianRupee className="h-4 w-4 mr-1" />UPI</TabsTrigger>
          <TabsTrigger value="fakeweb"><Globe className="h-4 w-4 mr-1" />Fake Web</TabsTrigger>
          <TabsTrigger value="redirect"><Route className="h-4 w-4 mr-1" />Redirect</TabsTrigger>
          <TabsTrigger value="phone"><Phone className="h-4 w-4 mr-1" />Phone</TabsTrigger>
        </TabsList>
        <TabsContent value="clipboard" className="mt-4"><ClipboardScanner /></TabsContent>
        <TabsContent value="offline" className="mt-4"><OfflineScanner /></TabsContent>
        <TabsContent value="emergency" className="mt-4"><EmergencyResponse /></TabsContent>
        <TabsContent value="link" className="mt-4"><SafeLinkPreview /></TabsContent>
        <TabsContent value="quiz" className="mt-4"><ScamQuiz /></TabsContent>
        <TabsContent value="ai" className="mt-4"><AiScamExplainer /></TabsContent>
        <TabsContent value="bank" className="mt-4"><BankImpersonationDetector /></TabsContent>
        <TabsContent value="upi" className="mt-4"><UpiSafetyChecker /></TabsContent>
        <TabsContent value="fakeweb" className="mt-4"><FakeWebsiteDetector /></TabsContent>
        <TabsContent value="redirect" className="mt-4"><UrlRedirectTracker /></TabsContent>
        <TabsContent value="phone" className="mt-4"><PhoneNumberChecker /></TabsContent>
      </Tabs>
    </div>
  );
}