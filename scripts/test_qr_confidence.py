import sys
import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(r"D:\my-app")
sys.path.insert(0, str(ROOT / "backend"))

p = ROOT / "staging_integration/ml_models.py"
backup = ROOT / "staging_integration/ml_models_pre_qr_confidence_fix.py.bak"

old = backup.read_text(encoding="utf-8")
new = p.read_text(encoding="utf-8")

old_lines = old.splitlines()
new_lines = new.splitlines()

assert len(old_lines) == len(new_lines)

changes = [
    (i + 1, before.strip(), after.strip())
    for i, (before, after) in enumerate(
        zip(old_lines, new_lines)
    )
    if before != after
]

assert changes == [
    (
        894,
        "confidence = float(probabilities[predicted_class_idx])",
        "confidence = float(probabilities[predicted_class_numeric])"
    )
], f"Unexpected changes: {changes}"

print("BACKUP AND TARGETED CHANGE: PASS")
s = importlib.util.spec_from_file_location(
    "app.core.ml_models", p
)
m = importlib.util.module_from_spec(s)
sys.modules[s.name] = m
s.loader.exec_module(m)

a = m.MLModelManager()
a.load_models()

assert a.qr_model_ready
assert np.isclose(a._qr_threshold, 0.05)

cases = [
    ("Benign", [0.97, 0.01, 0.02], "safe", 0.97),
    ("Malicious", [0.05, 0.90, 0.05], "high_risk", 0.90),
    ("Tampered", [0.03, 0.01, 0.96], "suspicious", 0.96),
    ("Threshold override", [0.80, 0.10, 0.10], "high_risk", 0.10),
    ("Threshold boundary", [0.90, 0.05, 0.05], "high_risk", 0.05),
    ("Below threshold", [0.91, 0.04, 0.05], "safe", 0.91),
]

passed = 0

for name, probs, verdict, confidence in cases:
    with patch.object(
        a._qr_model,
        "predict",
        return_value=np.array([probs])
    ):
        r = a._classify_qr_sync("Hello World")

    ok = (
        r.verdict == verdict
        and np.isclose(r.confidence, confidence)
    )

    print("\nTEST:", name)
    print("VERDICT:", r.verdict)
    print("CONFIDENCE:", r.confidence)
    print("EXPECTED CONFIDENCE:", confidence)
    print("RESULT:", "PASS" if ok else "FAIL")

    passed += int(ok)

print("\nQR CONFIDENCE TESTS:", f"{passed}/{len(cases)}")
print("FINAL:", "PASS" if passed == len(cases) else "FAIL")

sys.exit(0 if passed == len(cases) else 1)
