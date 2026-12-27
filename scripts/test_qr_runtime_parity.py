import sys
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import xgboost as xgb

from scipy.sparse import vstack, csr_matrix
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(r"D:\my-app")
sys.path.insert(0, str(ROOT / "backend"))

from phase3_qr_model_training import build_feature_matrix

MODEL = ROOT / "models/candidates/phase3/qr"
DATA = ROOT / "data/processed/phase6_8_training_ready/qr"

p = ROOT / "staging_integration/ml_models.py"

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

# Only trusted, locally trained model artifacts.
vectorizer = joblib.load(MODEL / "tfidf_vectorizer.pkl")
struct_names = joblib.load(MODEL / "struct_feature_names.pkl")

model = xgb.Booster(params={"nthread": 4})
model.load_model(str(MODEL / "qr_model.xgb"))
model.set_param({"nthread": 4})

threshold = float(
    (MODEL / "selected_threshold.txt").read_text().strip()
)

assert np.isclose(threshold, a._qr_threshold)

LABELS = {"benign": 0, "malicious": 1, "tampered": 2}

def predict_classes(probs):
    pred = probs.argmax(axis=1)
    pred[probs[:, 1] >= threshold] = 1
    return pred

all_pass = True
total = 0

for split, count in [("val", 155), ("test", 152)]:
    df = pd.read_csv(DATA / f"qr_{split}.csv")
    assert len(df) == count

    payloads = df["payload"].fillna("").astype(str)

    reference, _, names = build_feature_matrix(
        df,
        tfidf_vectorizer=vectorizer,
        fit=False
    )

    assert list(names) == list(struct_names)

    runtime = vstack([
        csr_matrix(a._build_qr_feature_vector(payload))
        for payload in payloads
    ], format="csr")

    reference = reference.tocsr()

    assert reference.shape == runtime.shape
    assert runtime.shape == (count, 5030)

    feature_match = np.allclose(
        reference.toarray(),
        runtime.toarray(),
        atol=1e-6,
        rtol=0
    )

    ref_probs = model.predict(xgb.DMatrix(reference))
    run_probs = model.predict(xgb.DMatrix(runtime))

    probability_match = np.allclose(
        ref_probs, run_probs,
        atol=1e-6, rtol=0
    )

    ref_pred = predict_classes(ref_probs)
    run_pred = predict_classes(run_probs)

    prediction_match = np.array_equal(
        ref_pred, run_pred
    )

    y = df["label"].map(LABELS).to_numpy()

    accuracy = accuracy_score(y, run_pred)
    macro_f1 = f1_score(
        y, run_pred, average="macro"
    )

    passed = (
        feature_match
        and probability_match
        and prediction_match
    )

    total += count
    all_pass &= passed

    print("\n" + "=" * 60)
    print("SPLIT:", split.upper())
    print("SAMPLES:", count)
    print("FEATURE SHAPE:", runtime.shape)
    print("FEATURE PARITY:", "PASS" if feature_match else "FAIL")
    print("PROBABILITY PARITY:", "PASS" if probability_match else "FAIL")
    print("PREDICTION PARITY:", "PASS" if prediction_match else "FAIL")
    print("MATCHING PREDICTIONS:", int((ref_pred == run_pred).sum()), "/", count)
    print("MAX PROBABILITY DIFFERENCE:", np.max(np.abs(ref_probs - run_probs)))
    print("ACCURACY:", round(accuracy * 100, 4))
    print("MACRO F1:", round(macro_f1 * 100, 4))

print("\n" + "=" * 60)
print("TOTAL SAMPLES:", total)
print("QR FEATURE AND PREDICTION PARITY:", "PASS" if all_pass else "FAIL")
print("NO RETRAINING PERFORMED")
print("NO URLS VISITED")
print("NO PRODUCTION CHANGES")

sys.exit(0 if all_pass else 1)
