from pathlib import Path
from datetime import datetime
import shutil

ROOT = Path(r"D:\my-app")
SRC = ROOT / "frontend" / "src"

BACKUP = ROOT / "backups" / (
    "qr_ui_final_fix_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

changes = {}

def read(path):
    return (SRC / path).read_text(encoding="utf-8")

def rep(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Source mismatch: {old}")
    return text.replace(old, new, 1)


# 1. QR-specific health score

path = "utils/risk.ts"
text = read(path)

helper = """
/** Derived QR display score, not a probability of safety. */
export function qrRiskToHealthPercent(
  riskScore: number | null | undefined,
  verdict: Verdict
): number {
  if (typeof riskScore !== 'number' ||
      !Number.isFinite(riskScore) ||
      riskScore < 0 || riskScore > 1) {
    return 0;
  }

  const r = riskScore;

  if (verdict === 'safe') {
    return Math.max(67, Math.min(100,
      Math.round(100 - r * 110)));
  }

  if (verdict === 'suspicious') {
    return Math.max(41, Math.min(66,
      Math.round(66 - ((r - 0.3) / 0.4) * 25)));
  }

  return Math.max(0, Math.min(40,
    Math.round(40 - ((r - 0.7) / 0.3) * 40)));
}

"""

text = rep(
    text,
    "export function healthStatusFromPercent(",
    helper + "export function healthStatusFromPercent("
)

changes[path] = text


# 2. Correct semicircular SVG geometry

path = "components/ui/SemiCircularGauge.tsx"
text = read(path)

text = rep(
    text,
    "A ${r} ${r} 0 ${largeArc} 0 ${x2} ${y2}",
    "A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2}"
)

changes[path] = text


# 3. QR scanner result

path = "pages/ScanQr.tsx"
text = read(path)

text = rep(
    text,
    "import { riskToHealthPercent, normalizeVerdict } from '../utils/risk';",
    "import { qrRiskToHealthPercent } from '../utils/risk';"
)

text = rep(
    text,
    "import { RiskBadge } from '../components/ui';",
    ""
)

text = rep(
    text,
    "riskToHealthPercent(result.risk_score)",
    "qrRiskToHealthPercent(result.risk_score, result.verdict)"
)

text = rep(
    text,
    "<RiskBadge verdict={normalizeVerdict(classification.risk)} />",
    '<p className="text-xs text-warning">Decoded only. Run Scan for security analysis.</p>'
)

text = rep(
    text,
    """    if (selectedFile.text?.length > MAX_QR_CHARS) {
      setError(`QR data exceeds 5000 character limit`);
      return;
    }
""",
    ""
)

text = rep(
    text,
    "if (!decodedData.trim()) { setError(t('scanner.qr.errors.noData')); return; }",
    """if (!decodedData.trim()) { setError(t('scanner.qr.errors.noData')); return; }
      if (decodedData.length > MAX_QR_CHARS) {
        setError('QR data exceeds 5000 character limit');
        return;
      }"""
)

text = rep(
    text,
    "if (!decoded) { setError('No QR code detected yet'); return; }",
    """if (!decoded) { setError('No QR code detected yet'); return; }
      if (decoded.length > MAX_QR_CHARS) {
        setError('QR data exceeds 5000 character limit');
        return;
      }"""
)

changes[path] = text


# 4. Classification panel

path = "components/ui/ClassificationPanel.tsx"
text = read(path)

text = rep(
    text,
    "healthStatusFromPercent, riskToHealthPercent, riskToPercent",
    "healthStatusFromPercent, riskToHealthPercent, qrRiskToHealthPercent, riskToPercent"
)

text = rep(
    text,
    "const healthPercent = riskToHealthPercent(result.risk_score);",
    """const healthPercent = type === 'qr'
    ? qrRiskToHealthPercent(result.risk_score, result.verdict)
    : riskToHealthPercent(result.risk_score);"""
)

text = rep(
    text,
    "const riskPercent = riskToPercent(result.risk_score);",
    """const riskPercent = type === 'qr'
    ? (result.risk_score ?? 0) * 100
    : riskToPercent(result.risk_score);"""
)

text = rep(
    text,
    ".sort(([a], [b]) => probabilityOrder(a) - probabilityOrder(b))",
    """.sort(([a], [b]) => type === 'qr'
                ? categories.indexOf(a) - categories.indexOf(b)
                : probabilityOrder(a) - probabilityOrder(b))"""
)

text = rep(
    text,
    "{ind.type}</span>",
    "{ind.type.replace(/_/g, ' ')}</span>"
)

changes[path] = text


# 5. QR breakdown

path = "components/ui/QrBreakdown.tsx"
text = read(path)

text = rep(
    text,
    'className="grid grid-cols-2 gap-3"',
    'className="grid grid-cols-1 sm:grid-cols-2 gap-3"'
)

text = rep(
    text,
    'className="text-sm font-medium text-text capitalize"',
    'className="text-sm font-medium text-text break-all min-w-0"'
)

text = rep(
    text,
    'className="mt-2 text-xs text-text-secondary capitalize"',
    'className="mt-2 text-xs text-text-secondary break-all"'
)

text = rep(
    text,
    '<a key={j} href={u} target="_blank" rel="noopener noreferrer" className="underline cursor-pointer ml-1 text-primary">',
    '<span key={j} className="ml-1 text-text-secondary font-mono break-all">'
)

text = rep(text, "</a>", "</span>")

text = rep(
    text,
    "{verdict}",
    "{t(`verdict.${verdict}`)}"
)

text = rep(
    text,
    'className="text-danger text-xs font-mono"',
    """className={`text-xs font-mono ${
                  verdict === 'safe' ? 'text-safe'
                  : verdict === 'suspicious' ? 'text-warning'
                  : 'text-danger'
                }`}"""
)

text = rep(
    text,
    "normalizeVerdict, riskToPercent",
    "normalizeVerdict"
)

text = rep(
    text,
    "const riskPercent = riskToPercent(entry.risk_score);",
    "const riskPercent = ((entry.risk_score ?? 0) * 100).toFixed(1);"
)

text = rep(
    text,
    "{isExpanded ? t('qr.hideExplanation') : t('qr.showExplanation')}",
    "{isExpanded ? 'Hide payload analysis' : 'Show payload analysis'}"
)

text = rep(
    text,
    "({Math.round((entry.explanation.confidence ?? 0) * 100)}%)",
    """{typeof entry.explanation.confidence === 'number'
                            ? ` (${(entry.explanation.confidence * 100).toFixed(1)}%)`
                            : ''}"""
)

changes[path] = text


# 6. Backup and verification

for relative in changes:
    source = SRC / relative
    destination = BACKUP / relative

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    shutil.copy2(source, destination)

    if source.read_bytes() != destination.read_bytes():
        raise RuntimeError(
            f"Backup failed: {relative}"
        )

print("BACKUP VERIFIED:", BACKUP)


# 7. Apply changes with rollback

try:
    for relative, content in changes.items():
        target = SRC / relative
        target.write_text(content, encoding="utf-8")

        if target.read_text(encoding="utf-8") != content:
            raise RuntimeError(
                f"Verification failed: {relative}"
            )

        print("PATCH VERIFIED:", relative)

except Exception:
    for relative in changes:
        shutil.copy2(
            BACKUP / relative,
            SRC / relative
        )

    print("ROLLBACK COMPLETED")
    raise

print("=" * 50)
print("QR UI PATCH: PASS")
print("Files updated:", len(changes))
print("Backend: UNCHANGED")
print("Models: UNCHANGED")
print("Datasets: UNCHANGED")
print("Compilation and browser tests: PENDING")
print("=" * 50)
