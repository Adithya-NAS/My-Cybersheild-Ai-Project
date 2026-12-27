from pathlib import Path
from datetime import datetime
import shutil

ROOT = Path(r"D:\my-app")
SRC = ROOT / "frontend" / "src"
BACKUP = ROOT / "backups" / (
    "qr_prediction_gauge_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

changes = {}

def read(path):
    return (SRC / path).read_text(encoding="utf-8")

def rep(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Source mismatch: {old}")
    return text.replace(old, new, 1)


# 1. QR prediction gauge

path = "pages/ScanQr.tsx"
text = read(path)

text = rep(
    text,
    "import { qrRiskToHealthPercent } from '../utils/risk';",
    ""
)

old = """<SemiCircularGauge value={qrRiskToHealthPercent(result.risk_score, result.verdict)} verdict={result.verdict} size={180} thickness={14} label={t(VERDICT_LABELS[result.verdict])} mode="health" />"""

new = """{qrModelConfidence(result) !== null &&
                qrPredictedClass(result) &&
                result.qr_model_verdict ? (
                <SemiCircularGauge
                  value={qrModelConfidence(result)! * 100}
                  verdict={result.qr_model_verdict}
                  size={180}
                  thickness={14}
                  label={t('scanner.qr.modelConfidence')}
                  mode="health"
                  showConfidence
                />
              ) : (
                <p className="text-text-muted">
                  {t('scanner.qr.modelConfidence')}: {t('scanner.notAvailable')}
                </p>
              )}"""

text = rep(text, old, new)

text = rep(
    text,
    "{VERDICT_ICONS[result.verdict]}",
    "{VERDICT_ICONS[result.verdict]}"
    + '\n                  <span className="text-xs text-text-muted">'
    + "{t('scanner.authoritativeVerdict')}</span>"
)

changes[path] = text


# 2. Gauge confidence display
# Existing dashboard and analytics modes unchanged.

path = "components/ui/SemiCircularGauge.tsx"
text = read(path)

text = rep(
    text,
    "mode?: 'risk' | 'health';",
    """mode?: 'risk' | 'health';
  showConfidence?: boolean;"""
)

text = rep(
    text,
    "mode = 'risk',",
    """mode = 'risk',
  showConfidence = false,"""
)

text = rep(
    text,
    '<p className="text-3xl font-bold text-text">{displayScore}</p>',
    """<p className="text-3xl font-bold text-text">
          {showConfidence ? `${clamped.toFixed(1)}%` : displayScore}
        </p>"""
)

text = rep(
    text,
    "{safeMode ? `${displayScore}%` : label || statusText}",
    """{showConfidence
            ? label || 'Model Confidence'
            : safeMode ? `${displayScore}%` : label || statusText}"""
)

changes[path] = text


# 3. Remove custom QR health score from panel

path = "components/ui/ClassificationPanel.tsx"
text = read(path)

text = rep(
    text,
    "healthStatusFromPercent, riskToHealthPercent, qrRiskToHealthPercent, riskToPercent",
    "healthStatusFromPercent, riskToHealthPercent, riskToPercent"
)

text = rep(
    text,
    """const healthPercent = type === 'qr'
    ? qrRiskToHealthPercent(result.risk_score, result.verdict)
    : riskToHealthPercent(result.risk_score);""",
    "const healthPercent = riskToHealthPercent(result.risk_score);"
)

old = """        <div className="rounded-lg border border-border bg-card p-3">
          <p className="text-xs text-text-muted">{t('scanner.inputSafetyHealth')}</p>
          <p className="mt-1 font-mono font-medium text-text">
            {healthPercent}% <span className="text-text-muted">({healthBand === 'safe' ? t('verdict.safe') : healthBand === 'suspicious' ? t('verdict.suspicious') : t('verdict.high_risk')})</span>
          </p>
        </div>"""

new = """        {type !== 'qr' && (
""" + old + """
        )}"""

text = rep(text, old, new)

changes[path] = text


# 4. Verified backup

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


# 5. Apply with rollback

try:
    for relative, content in changes.items():
        target = SRC / relative
        target.write_text(content, encoding="utf-8")

        if target.read_text(encoding="utf-8") != content:
            raise RuntimeError(
                f"Write verification failed: {relative}"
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
print("QR PREDICTION GAUGE PATCH: PASS")
print("Files updated:", len(changes))
print("Backend: UNCHANGED")
print("Models: UNCHANGED")
print("Datasets: UNCHANGED")
print("Dashboard and Analytics logic: UNCHANGED")
print("Compilation and browser tests: PENDING")
print("=" * 50)
