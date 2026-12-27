from pathlib import Path
from datetime import datetime
import shutil

ROOT = Path(r"D:\my-app")
SRC = ROOT / "frontend" / "src"
BACKUP = ROOT / "backups" / (
    "scanner_confidence_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

changes = {}

def read(path):
    return (SRC / path).read_text(encoding="utf-8")

def rep(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError("Source mismatch: " + old)
    return text.replace(old, new, 1)

# Shared prediction and confidence logic

path = "components/ui/ClassificationPanel.tsx"
text = read(path)

helper = """
export function scannerPrediction(
  result: ScanResult,
  type: 'text' | 'url' | 'image'
): { prediction: string; confidence: number; verdict: Verdict } | null {
  if (isDemoResult(result)) return null;

  let prediction: string | undefined;
  let probabilities: Record<string, number> | undefined;

  if (type === 'image') {
    if (!result.image_cnn_enabled) return null;

    prediction = result.image_cnn_verdict === 'safe'
      ? 'safe'
      : result.image_cnn_verdict === 'high_risk'
      ? 'phishing'
      : undefined;

    probabilities = result.image_cnn_probabilities;
  } else {
    prediction = result.ml_prediction
      ?? result.explanation?.predicted_class;
    probabilities = result.probabilities;
  }

  if (!prediction || !probabilities) return null;

  prediction = prediction.toLowerCase();

  const allowed = type === 'text'
    ? ['safe', 'spam', 'phishing', 'scam']
    : ['safe', 'phishing'];

  if (!allowed.includes(prediction)) return null;

  const confidence = probabilities[prediction];

  if (typeof confidence !== 'number' ||
      !Number.isFinite(confidence) ||
      confidence < 0 || confidence > 1) {
    return null;
  }

  const verdict: Verdict = prediction === 'safe'
    ? 'safe'
    : prediction === 'spam'
    ? 'suspicious'
    : 'high_risk';

  return { prediction, confidence, verdict };
}

"""

text = rep(
    text,
    "export function ClassificationPanel(",
    helper + "export function ClassificationPanel("
)

text = rep(
    text,
    "import { healthStatusFromPercent, riskToHealthPercent, riskToPercent } from '../../utils/risk';",
    ""
)

text = rep(
    text,
    "url: ['safe', 'suspicious', 'phishing', 'malicious'],",
    "url: ['safe', 'phishing'],"
)

text = rep(
    text,
    "image: ['safe', 'suspicious', 'phishing', 'scam'],",
    "image: ['safe', 'phishing'],"
)

start = text.index("  const probabilities = type === 'qr'")
end = text.index("  const demo = isDemoResult(result);", start)

text = text[:start] + """  const model = type === 'qr'
    ? null : scannerPrediction(result, type);

  const probabilities = type === 'qr'
    ? result.qr_model_probabilities
    : type === 'image'
    ? result.image_cnn_probabilities
    : result.probabilities;

  const hasProbabilities = !!probabilities &&
    Object.keys(probabilities).length > 0;

  const confidence = type === 'qr'
    ? qrModelConfidence(result)
    : model?.confidence ?? null;

  const predictedClass = type === 'qr'
    ? qrPredictedClass(result)
    : model?.prediction ?? null;

  const riskPercent =
    typeof result.risk_score === 'number' &&
    Number.isFinite(result.risk_score) &&
    result.risk_score >= 0 &&
    result.risk_score <= 1
      ? result.risk_score * 100 : null;

""" + text[end:]

text = rep(
    text,
    "{riskPercent.toFixed(1)}%",
    "{riskPercent !== null ? `${riskPercent.toFixed(1)}%` : t('scanner.notAvailable')}"
)

start = text.index("        {type !== 'qr' && (")
end = text.index("        )}", start) + len("        )}")
text = text[:start] + text[end:]

text = rep(
    text,
    "label === 'spam' || label === 'suspicious' || label === 'malicious' ? 'danger' : label === 'phishing' || label === 'tampered' ? 'warning'",
    "label === 'phishing' || label === 'scam' || label === 'malicious' ? 'danger' : label === 'spam' || label === 'suspicious' || label === 'tampered' ? 'warning'"
)

changes[path] = text

# Update Text, URL and Image gauges

for scanner in ("Text", "Url", "Image"):
    kind = scanner.lower()
    path = f"pages/Scan{scanner}.tsx"
    text = read(path)

    text = rep(
        text,
        "import { ClassificationPanel } from '../components/ui';",
        "import { ClassificationPanel, scannerPrediction } from '../components/ui/ClassificationPanel';"
    )

    text = rep(
        text,
        "import { riskToHealthPercent } from '../utils/risk';",
        ""
    )

    text = rep(
        text,
        "  const [loading, setLoading] = useState(false);",
        f"""  const model = result
    ? scannerPrediction(result, '{kind}')
    : null;
  const [loading, setLoading] = useState(false);"""
    )

    start = text.index("                <SemiCircularGauge")
    end = text.index("/>", start) + 2

    label = "CNN Model Confidence" if kind == "image" else "Model Confidence"

    gauge = """                {model ? (
                  <SemiCircularGauge
                    value={model.confidence * 100}
                    verdict={model.verdict}
                    size={180}
                    thickness={14}
                    label="LABEL"
                    mode="health"
                    showConfidence
                  />
                ) : (
                  <p className="text-text-muted">
                    {t('scanner.notAvailable')}
                  </p>
                )}
                <p className="text-sm font-semibold capitalize">
                  {model?.prediction ?? t('scanner.notAvailable')}
                </p>""".replace("LABEL", label)

    text = text[:start] + gauge + text[end:]

    text = rep(
        text,
        "{VERDICT_ICONS[result.verdict]}",
        "{VERDICT_ICONS[result.verdict]}"
        + '\n                    <span className="text-xs text-text-muted">'
        + "{t('scanner.authoritativeVerdict')}</span>"
    )

    old = """                  <p className="text-sm text-text-secondary">
                    {t('scanner.KIND.confidence')}: {((result.confidence ?? 0) * 100).toFixed(1)}%
                  </p>
                  <p className="text-xs text-text-muted mt-1">
                    {t('scanner.KIND.modelPrediction')}: {result.ml_prediction}
                  </p>""".replace("KIND", kind)

    text = rep(text, old, "")
    changes[path] = text

# Verify backups before modifying files

for relative in changes:
    source = SRC / relative
    destination = BACKUP / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)

    if source.read_bytes() != destination.read_bytes():
        raise RuntimeError("Backup failed: " + relative)

print("BACKUP VERIFIED:", BACKUP)

# Apply changes with rollback on write failure

try:
    for relative, content in changes.items():
        target = SRC / relative
        target.write_text(content, encoding="utf-8")

        if target.read_text(encoding="utf-8") != content:
            raise RuntimeError("Write verification failed")

        print("PATCH VERIFIED:", relative)

except Exception:
    for relative in changes:
        shutil.copy2(BACKUP / relative, SRC / relative)
    print("ROLLBACK COMPLETED")
    raise

print("=" * 50)
print("SCANNER CONFIDENCE PATCH: PASS")
print("Files updated:", len(changes))
print("Text, URL, Image gauges: UPDATED")
print("QR gauge: UNCHANGED")
print("Dashboard and Analytics: UNCHANGED")
print("Backend, models, datasets: UNCHANGED")
print("Runtime verification: PENDING")
print("=" * 50)
