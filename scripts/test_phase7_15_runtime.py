import sys
import importlib.util
import numpy as np

p = r"D:\my-app\staging_integration\ml_models.py"

s = importlib.util.spec_from_file_location(
    "app.core.ml_models", p
)
m = importlib.util.module_from_spec(s)
sys.modules[s.name] = m
s.loader.exec_module(m)

a = m.MLModelManager()
a.load_models()

assert a.text_model_ready
assert a._metadata["text_classifier"].version == "7.15.0"

shape = a._build_text_features("hello").shape
assert shape == (1, 50000)

print("MODEL LOADING: PASS")
print("FEATURE SHAPE:", shape)

samples = [
    "Hello, we have a class tomorrow.",
    "Congratulations! You won a lottery. Pay a fee to claim your prize.",
    "Your bank account is locked. Verify your password immediately.",
    "Special offer! Buy now and get 50 percent discount.",
]

passed = 0

for i, text in enumerate(samples, 1):
    print("\n" + "=" * 60)
    print("TEST:", i)
    print("INPUT:", text)

    r = a._classify_text_sync(text, "auto")
    e = a.explain_text(text)

    labels = ["safe", "spam", "phishing", "scam"]
    probs = np.array([r.probabilities.get(k, 0) for k in labels])
    expected = labels[int(np.argmax(probs * [1, 8, 2, 1]))]

    checks = {
        "Probability keys": set(r.probabilities) == set(labels),
        "Probability sum": np.isclose(probs.sum(), 1.0),
        "Class consistency": e.get("predicted_class") == expected,
        "Confidence consistency": np.isclose(
            e.get("confidence", -1), r.confidence
        ),
        "Selected class confidence": np.isclose(
            r.confidence, r.probabilities.get(expected, -1)
        ),
        "SHAP available": e.get("shap_available") is True,
        "SHAP features": bool(e.get("ml_explanation")),
    }

    print("VERDICT:", r.verdict)
    print("PROBABILITIES:", r.probabilities)
    print("EXPECTED WEIGHTED CLASS:", expected)
    print("EXPLAINED CLASS:", e.get("predicted_class"))
    print("CONFIDENCE:", r.confidence)

    for name, ok in checks.items():
        print(name, "PASS" if ok else "FAIL")

    if all(checks.values()):
        passed += 1

print("\n" + "=" * 60)
print(f"RUNTIME TESTS: {passed}/{len(samples)} PASS")
print("FINAL:", "PASS" if passed == len(samples) else "FAIL")
