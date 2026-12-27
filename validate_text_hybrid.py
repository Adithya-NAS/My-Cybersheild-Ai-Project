from pathlib import Path
import ast
import re
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics import classification_report, confusion_matrix

root = Path(r"D:\my-app")
model_dir = root / "models/candidates/phase7_15_resumed_20261225_085958"
data_path = root / "data/processed/phase6_8_training_ready/text/val/text_val.csv"

source = root / "staging_integration/ml_models.py"
tree = ast.parse(source.read_text(encoding="utf-8-sig"))

node = next(
    n for n in ast.walk(tree)
    if isinstance(n, ast.FunctionDef)
    and n.name == "_text_rule_evidence"
)

module = ast.Module(body=[node], type_ignores=[])
namespace = {}
exec(compile(module, "<hybrid_rules>", "exec"), namespace)
rules = namespace["_text_rule_evidence"]

df = pd.read_csv(data_path, keep_default_na=False)

model = joblib.load(model_dir / "text_classifier.pkl")
word = joblib.load(model_dir / "word_vectorizer.pkl")
char = joblib.load(model_dir / "char_vectorizer.pkl")
label_map = joblib.load(model_dir / "label_map.pkl")

labels = ["safe", "spam", "phishing", "scam"]
assert label_map == dict(zip(labels, range(4)))
assert list(model.classes_) == [0, 1, 2, 3]

y = df["label_encoded"].to_numpy(dtype=int)
assert len(df) == 34779

baseline = []
hybrid = []
weights = np.array([1.0, 8.0, 2.0, 1.0])

print("VALIDATION ROWS:", len(df), flush=True)

for start in range(0, len(df), 500):
    texts = df["text"].iloc[start:start+500].astype(str).tolist()
    normalized = [
        re.sub(r"\s+", " ", t.lower().strip())
        for t in texts
    ]

    X = hstack([
        word.transform(normalized),
        char.transform(normalized)
    ], format="csr", dtype=np.float32)

    probabilities = model.predict_proba(X)
    predictions = np.argmax(probabilities * weights, axis=1)

    for text, pred in zip(texts, predictions):
        pred = int(pred)
        corrected = pred
        evidence = rules(None, text)

        if evidence and pred in (2, 3):
            label = evidence[0]["matched_value"]
            if label in ("phishing", "scam"):
                corrected = label_map[label]

        baseline.append(pred)
        hybrid.append(corrected)

    if start % 5000 == 0:
        print("Processed:", min(start+500, len(df)), flush=True)

baseline = np.array(baseline)
hybrid = np.array(hybrid)

reports = {}

for name, pred in [
    ("BASELINE", baseline),
    ("HYBRID", hybrid)
]:
    print("\n===", name, "===")

    print(classification_report(
        y, pred,
        labels=list(range(4)),
        target_names=labels,
        digits=4,
        zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(y, pred, labels=list(range(4))))

    reports[name] = classification_report(
        y, pred,
        labels=list(range(4)),
        target_names=labels,
        output_dict=True,
        zero_division=0
    )

changed = baseline != hybrid

print("\n=== FINAL COMPARISON ===")
print("Changed predictions:", int(changed.sum()))
print("Corrected errors:", int(
    ((baseline != y) & (hybrid == y)).sum()
))
print("New errors:", int(
    ((baseline == y) & (hybrid != y)).sum()
))

b = reports["BASELINE"]
h = reports["HYBRID"]

print("Baseline macro F1:", b["macro avg"]["f1-score"])
print("Hybrid macro F1:", h["macro avg"]["f1-score"])

checks = [
    h["accuracy"] >= b["accuracy"],
    h["macro avg"]["f1-score"] > b["macro avg"]["f1-score"],
    all(
        h[label][metric] >= b[label][metric]
        for label in labels
        for metric in ("precision", "recall", "f1-score")
    )
]

print("VALIDATION GATE:", "PASS" if all(checks) else "FAIL")
print("MODEL CHANGED: NO")
print("DATASET CHANGED: NO")
print("PRODUCTION CHANGED: NO")
