from pathlib import Path
from datetime import datetime
import shutil
import re

ROOT = Path(r"D:\my-app")
SRC = ROOT / "frontend" / "src"

BACKUP = ROOT / "backups" / (
    "qr_frontend_fix_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

changes = {}

def read(path):
    return (SRC / path).read_text(encoding="utf-8")

def replace(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Source mismatch: {old}")
    return text.replace(old, new, 1)


# 1. API response types

path = "types/index.ts"
text = read(path)

fields = """
  qr_model_confidence?: number | null;
  qr_model_probabilities?: Record<string, number> | null;
  qr_model_verdict?: Verdict | null;
"""

text = replace(
    text,
    "export interface ScanResult {",
    "export interface ScanResult {" + fields +
    "  primary_qr_index?: number | null;\n"
)

text = replace(
    text,
    "export interface QrCodeEntry {",
    "export interface QrCodeEntry {" + fields
)

changes[path] = text


# 2. Classification panel

path = "components/ui/ClassificationPanel.tsx"
text = read(path)

helper = """
export function qrPredictedClass(result: ScanResult): string | null {
  const p = result.qr_model_probabilities;

  if (!p || Object.keys(p).length === 0) return null;

  switch (result.qr_model_verdict) {
    case 'safe': return 'benign';
    case 'high_risk': return 'malicious';
    case 'suspicious': return 'tampered';
    default: return null;
  }
}

export function qrModelConfidence(result: ScanResult): number | null {
  if (!qrPredictedClass(result)) return null;

  const c = result.qr_model_confidence;

  return typeof c === 'number' &&
    Number.isFinite(c) && c >= 0 && c <= 1
      ? c : null;
}

"""

text = replace(
    text,
    "export function ClassificationPanel(",
    helper + "export function ClassificationPanel("
)

text = replace(
    text,
    "qr: ['safe', 'suspicious', 'phishing', 'malicious'],",
    "qr: ['benign', 'malicious', 'tampered'],"
)

text = replace(
    text,
    "const probabilities = result.probabilities;",
    """const probabilities = type === 'qr'
    ? result.qr_model_probabilities
    : result.probabilities;"""
)

text = replace(
    text,
    """const confidence =
    typeof result.confidence === 'number' && Number.isFinite(result.confidence) ? result.confidence : null;""",
    """const confidence = type === 'qr'
    ? qrModelConfidence(result)
    : typeof result.confidence === 'number' &&
      Number.isFinite(result.confidence)
      ? result.confidence : null;"""
)

text = replace(
    text,
    "const predictedClass = result.explanation?.predicted_class ?? result.ml_prediction ?? null;",
    """const predictedClass = type === 'qr'
    ? qrPredictedClass(result)
    : result.explanation?.predicted_class
      ?? result.ml_prediction ?? null;"""
)

text = replace(
    text,
    "{t('scanner.confidence')}",
    "{t(type === 'qr' ? 'scanner.qr.modelConfidence' : 'scanner.confidence')}"
)

text = replace(
    text,
    "l === 'safe' ? 'verdict.safe'",
    """l === 'benign' ? 'class.benign'
    : l === 'tampered' ? 'class.tampered'
    : l === 'safe' ? 'verdict.safe'"""
)

text = replace(
    text,
    "if (!key.includes('.')) return v;",
    "if (v && v !== key && v !== key.split('.').pop()) return v;"
)

text = replace(
    text,
    "label === 'safe' ? 'safe'",
    "(label === 'safe' || label === 'benign') ? 'safe'"
)

text = replace(
    text,
    "label === 'spam' || label === 'suspicious' ? 'danger'",
    "label === 'spam' || label === 'suspicious' || label === 'malicious' ? 'danger'"
)

text = replace(
    text,
    "label === 'phishing' ? 'warning'",
    "label === 'phishing' || label === 'tampered' ? 'warning'"
)

changes[path] = text


# 3. QR scanner result card

path = "pages/ScanQr.tsx"
text = read(path)

text, count = re.subn(
    r"import\s*\{\s*ClassificationPanel\s*\}",
    "import { ClassificationPanel, qrPredictedClass, qrModelConfidence }",
    text
)

if count != 1:
    raise RuntimeError("ClassificationPanel import mismatch")

text = replace(
    text,
    "{t('scanner.qr.confidence')}",
    "{t('scanner.qr.modelConfidence')}"
)

text = replace(
    text,
    "{((result.confidence ?? 0) * 100).toFixed(1)}%",
    """{qrModelConfidence(result) !== null
      ? `${(qrModelConfidence(result)! * 100).toFixed(1)}%`
      : t('scanner.notAvailable')}"""
)

text = replace(
    text,
    "{result.ml_prediction}",
    """{qrPredictedClass(result)
      ? t(`class.${qrPredictedClass(result)}`)
      : t('scanner.notAvailable')}"""
)

changes[path] = text


# 4. Translation correction

path = "i18n/translations.ts"
text = read(path)

labels = [
    {
        "class.benign": "Benign",
        "class.malicious": "Malicious",
        "class.tampered": "Tampered",
        "scanner.confidence": "Model confidence",
        "scanner.qr.modelConfidence": "QR Model Confidence",
        "scanner.probabilitiesDisclaimer":
            "Model estimates, not guarantees of safety."
    },
    {
        "class.benign": "ನಿರಪಾಯ",
        "class.malicious": "ಹಾನಿಕಾರಕ",
        "class.tampered": "ತಿರುಚಲಾದ",
        "scanner.confidence": "ಮಾದರಿಯ ವಿಶ್ವಾಸ ಮಟ್ಟ",
        "scanner.qr.modelConfidence": "QR ಮಾದರಿಯ ವಿಶ್ವಾಸ ಮಟ್ಟ",
        "scanner.probabilitiesDisclaimer":
            "ಇವು ಮಾದರಿಯ ಅಂದಾಜುಗಳು, ಸುರಕ್ಷತೆಯ ಖಾತರಿಯಲ್ಲ."
    },
    {
        "class.benign": "हानिरहित",
        "class.malicious": "हानिकारक",
        "class.tampered": "छेड़छाड़ किया गया",
        "scanner.confidence": "मॉडल का विश्वास स्तर",
        "scanner.qr.modelConfidence": "QR मॉडल का विश्वास स्तर",
        "scanner.probabilitiesDisclaimer":
            "ये मॉडल के अनुमान हैं, सुरक्षा की गारंटी नहीं।"
    }
]

for key in labels[0]:
    pattern = rf"(?m)^[ \t]*'{re.escape(key)}'\s*:"
    count = len(re.findall(pattern, text))

    if count == 3:
        continue

    if count != 0:
        raise RuntimeError(
            f"Partial or duplicate translation: {key}"
        )

    anchors = list(re.finditer(
        r"(?m)^([ \t]*)'scanner\.predictedClass':",
        text
    ))

    if len(anchors) != 3:
        raise RuntimeError("Translation structure mismatch")

    for i in reversed(range(3)):
        anchor = anchors[i]
        line = (
            f"{anchor.group(1)}"
            f"'{key}': '{labels[i][key]}',\n"
        )

        text = (
            text[:anchor.start()] +
            line +
            text[anchor.start():]
        )

for key in labels[0]:
    pattern = rf"(?m)^[ \t]*'{re.escape(key)}'\s*:"

    if len(re.findall(pattern, text)) != 3:
        raise RuntimeError(
            f"Translation verification failed: {key}"
        )

changes[path] = text


# 5. Verified backup

for relative in changes:
    source = SRC / relative
    destination = BACKUP / relative

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(source, destination)

    if source.read_bytes() != destination.read_bytes():
        raise RuntimeError(
            f"Backup verification failed: {relative}"
        )

print("BACKUP VERIFIED:", BACKUP)


# 6. Apply patch with rollback

try:
    for relative, content in changes.items():
        target = SRC / relative

        target.write_text(
            content,
            encoding="utf-8"
        )

        if target.read_text(
            encoding="utf-8"
        ) != content:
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

print("\n" + "=" * 50)
print("QR FRONTEND SOURCE PATCH: PASS")
print("Files updated:", len(changes))
print("Backend: UNCHANGED")
print("Models: UNCHANGED")
print("Datasets: UNCHANGED")
print("TypeScript and browser tests: PENDING")
print("=" * 50)