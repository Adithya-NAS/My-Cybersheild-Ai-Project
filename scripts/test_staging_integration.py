
import sys
import importlib.util
from pathlib import Path

BASE = Path(r"D:\my-app")
sys.path.insert(0, str(BASE / "backend"))

spec = importlib.util.spec_from_file_location(
    "staging_ml_models",
    BASE / "staging_integration/ml_models.py"
)

module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

manager = module.MLModelManager()
manager.load_models()

print("\n===== MODEL HEALTH =====")

for name, metadata in manager.get_metadata().items():
    print(name, metadata.version, metadata.classes)

assert manager.text_model_ready, "Text model not ready"
assert manager.url_model_ready, "URL model not ready"
assert manager.qr_model_ready, "QR model not ready"

assert manager.get_metadata()["text_classifier"].version == "7.2.0"
assert manager.get_metadata()["url_classifier"].version == "7.14.0"

print("Model loading: PASS")

failures = []

print("\n===== TEXT SCANNER =====")

texts = [
    "Hello, we have a class tomorrow.",
    "Congratulations! Claim your free lottery prize.",
    "Your bank account is suspended. Verify your password immediately.",
]

for text in texts:
    result = manager._classify_text_sync(text, "auto")
    explanation = manager.explain_text(text)

    print("\nInput:", text)
    print("Verdict:", result.verdict)
    print("Probabilities:", result.probabilities)
    print("Predicted class:", explanation["predicted_class"])
    print("SHAP:", explanation["shap_available"])

    if not explanation["shap_available"]:
        failures.append("Text SHAP unavailable")

    label = explanation["predicted_class"]

    if label not in result.probabilities:
        failures.append("Text label mismatch")
    else:
        expected, _ = manager._map_text_verdict(
            label, result.probabilities[label]
        )

        if result.verdict != expected:
            failures.append("Text verdict mismatch")

        if abs(result.confidence - explanation["confidence"]) > 1e-6:
            failures.append("Text confidence mismatch")

print("\n===== URL SCANNER =====")

urls = [
    "google.com",
    "www.google.com",
    "https://google.com",
    "https://www.google.com",
    "https://google.com/",
    "https://www.google.com/",
    "http://www.google.com",
]

expected_probs = [
    0.092975,
    0.438167,
    0.168416,
    0.540580,
    0.158273,
    0.619425,
    0.626985,
]

for url, expected in zip(urls, expected_probs):
    result = manager._classify_url_sync(url)
    explanation = manager.explain_url(url)

    prob = result.probabilities.get("phishing", -1)

    print("\nURL:", url)
    print("Verdict:", result.verdict)
    print("Phishing probability:", prob)
    print("SHAP:", explanation["shap_available"])

    parity = abs(prob - expected) < 1e-5

    print("Prediction parity:", "PASS" if parity else "FAIL")

    if not parity:
        failures.append("URL probability mismatch: " + url)

    if result.verdict != "safe":
        failures.append("Google false positive: " + url)

    if explanation["predicted_class"] != "safe":
        failures.append("URL explanation label mismatch")

    if abs(result.confidence - explanation["confidence"]) > 1e-6:
        failures.append("URL confidence mismatch")

    if not explanation["shap_available"]:
        failures.append("URL SHAP unavailable")

print("\n===== FINAL SUMMARY =====")

if failures:
    for failure in failures:
        print("FAIL:", failure)

    print("STAGING SMOKE TEST: FAIL")
else:
    print("STAGING SMOKE TEST: PASS")

print("Production files unchanged.")
print("No URLs visited.")

manager._executor.shutdown(wait=True)

sys.exit(1 if failures else 0)
