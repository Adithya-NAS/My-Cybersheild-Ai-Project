import gc
import json
import time
import hashlib
import warnings
import traceback
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime
from scipy.sparse import hstack, vstack
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

ROOT = Path(r"D:\my-app")
DATA = ROOT / "data/processed/phase6_8_training_ready/text"
BASE = ROOT / "models/candidates/phase7_15_resumed_20261225_085958"
PREV = ROOT / "models/candidates/phase7_final_automated_v2"

OUT = ROOT / "models/candidates" / (
    "phase7_final_repair_v3_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

START = time.time()
LABELS = ["safe", "spam", "phishing", "scam"]
LIMIT = 12000

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()

def save_json(name, value):
    (OUT / name).write_text(
        json.dumps(value, indent=2),
        encoding="utf-8"
    )

def normalize(text):
    text = str(text)
    if len(text) > LIMIT:
        text = text[:6000] + " " + text[-5999:]
    return " ".join(text.lower().split())

def evaluate(y, pred):
    p, r, f, support = precision_recall_fscore_support(
        y, pred, labels=[0,1,2,3], zero_division=0
    )

    result = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "weighted_f1": float(np.average(f, weights=support))
    }

    for i, label in enumerate(LABELS):
        result[label + "_precision"] = float(p[i])
        result[label + "_recall"] = float(r[i])
        result[label + "_f1"] = float(f[i])

    return result

def rank(metrics):
    return (
        sum(v >= 0.90 for v in metrics.values()),
        min(metrics.values()),
        metrics["macro_f1"]
    )

try:
    print("=" * 65, flush=True)
    print("FINAL TEXT REPAIR V3", flush=True)
    print("=" * 65, flush=True)

    config = json.loads(
        (PREV / "pipeline_config.json").read_text()
    )

    protected = config["input_hashes"]

    print("\n[1] VERIFYING ORIGINAL FILES", flush=True)

    for name, expected in protected.items():
        assert sha256(Path(name)) == expected, name

    print("ORIGINAL HASHES: PASS", flush=True)

    print("\n[2] LOADING DATASETS", flush=True)

    train = pd.read_csv(
        DATA / "train/text_train.csv",
        usecols=["text", "label_encoded", "source"],
        low_memory=False
    )

    val = pd.read_csv(
        DATA / "val/text_val.csv",
        usecols=["text", "label_encoded"],
        low_memory=False
    )

    assert train.text.notna().all()
    assert val.text.notna().all()

    y_train = train.label_encoded.to_numpy(dtype=np.int32)
    y_val = val.label_encoded.to_numpy(dtype=np.int32)

    assert set(y_train) == {0,1,2,3}
    assert set(y_val) == {0,1,2,3}

    print("TRAIN:", len(train), flush=True)
    print("VALIDATION:", len(val), flush=True)

    print("\n[3] LOADING VERIFIED VECTORIZERS", flush=True)

    word = joblib.load(BASE / "word_vectorizer.pkl")
    char = joblib.load(BASE / "char_vectorizer.pkl")

    def transform(series, name):
        blocks = []

        for start in range(0, len(series), 500):
            batch = [
                normalize(t)
                for t in series.iloc[start:start+500]
            ]

            block = hstack([
                word.transform(batch),
                char.transform(batch)
            ], format="csr", dtype=np.float32)

            blocks.append(block)

            if start % 10000 == 0:
                print(
                    name, min(start+500, len(series)),
                    "/", len(series), flush=True
                )

        result = vstack(blocks, format="csr")
        del blocks
        gc.collect()

        assert result.shape[1] == 50000
        return result

    print("\n[4] MEMORY-EFFICIENT FEATURES", flush=True)

    X_train = transform(train.text, "TRAIN")
    X_val = transform(val.text, "VALIDATION")

    print("TRAIN SHAPE:", X_train.shape, flush=True)
    print("VALIDATION SHAPE:", X_val.shape, flush=True)

    print("\n[5] CONTROLLED SAMPLE WEIGHTS", flush=True)

    ambiguous = train.source.str.contains(
        r"ceas_08|enron|ling|spamassasin|trec_05|trec_06|trec_07",
        case=False, regex=True, na=False
    ).to_numpy() & (y_train == 2)

    weights = np.ones(len(train), dtype=np.float64)
    weights[ambiguous] = 0.5

    print("AMBIGUOUS DOWNWEIGHTED:", int(ambiguous.sum()))
    print("ORIGINAL LABELS CHANGED: NO")
    print("UNVERIFIED SPAM ADDED: NO")

    del train, val
    gc.collect()

    print("\n[6] TARGETED L-BFGS TRAINING", flush=True)

    settings = [
        ("lbfgs_controlled", 1.0, [1, 8, 1, 2]),
        ("lbfgs_spam_focus", 2.0, [1, 16, 1, 2])
    ]

    results = []
    failures = []

    for name, c, class_weights in settings:
        print("\nTRAINING:", name, flush=True)
        started = time.time()

        try:
            model = LogisticRegression(
                C=c,
                solver="lbfgs",
                max_iter=1000,
                tol=0.0001,
                random_state=42
            )

            sw = weights * np.asarray(class_weights)[y_train]
            sw /= sw.mean()

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(X_train, y_train, sample_weight=sw)

            converged = not any(
                issubclass(w.category, ConvergenceWarning)
                for w in caught
            )

            print("CONVERGED:", converged, flush=True)
            print("ITERATIONS:", model.n_iter_, flush=True)

            if not converged:
                raise RuntimeError("Non-convergence")

            assert np.isfinite(model.coef_).all()

            pred = model.predict(X_val)
            metrics = evaluate(y_val, pred)

            path = OUT / (name + ".pkl")
            joblib.dump(model, path, compress=3)

            result = {
                "name": name,
                "converged": True,
                "class_weights": class_weights,
                "C": c,
                "metrics": metrics,
                "metrics_passed": sum(
                    v >= 0.90 for v in metrics.values()
                ),
                "confusion_matrix": confusion_matrix(
                    y_val, pred, labels=[0,1,2,3]
                ).tolist(),
                "model_sha256": sha256(path),
                "elapsed_minutes": (time.time()-started)/60
            }

            results.append(result)
            save_json(name + "_checkpoint.json", result)

            for key, value in metrics.items():
                print(f"{key:24s}: {value*100:.2f}%")

            print("PASSED:", result["metrics_passed"], "/17")

            del model, pred, sw
            gc.collect()

            if result["metrics_passed"] == 17:
                break

        except Exception as exc:
            failures.append({
                "model": name,
                "error": str(exc)
            })
            save_json("failures.json", failures)
            print("MODEL FAILED:", str(exc), flush=True)

    print("\n[7] FINAL COMPARISON", flush=True)

    baseline = json.loads(
        (PREV / "baseline_metrics.json").read_text()
    )

    best = max(
        results,
        key=lambda x: rank(x["metrics"])
    ) if results else None

    strict_pass = bool(
        best and best["metrics_passed"] == 17
    )

    improved = bool(
        best and rank(best["metrics"]) > rank(baseline)
    )

    if best:
        print(f"{'METRIC':24s} {'BASELINE':>10s} {'REPAIR':>10s}")

        for key, value in best["metrics"].items():
            print(
                f"{key:24s} "
                f"{baseline[key]*100:9.2f}% "
                f"{value*100:9.2f}%"
            )

        joblib.dump(word, OUT / "word_vectorizer.pkl")
        joblib.dump(char, OUT / "char_vectorizer.pkl")
        joblib.dump(
            {name: i for i, name in enumerate(LABELS)},
            OUT / "label_map.pkl"
        )

    print("\n[8] VERIFYING ORIGINAL FILES AGAIN")

    for name, expected in protected.items():
        assert sha256(Path(name)) == expected, name

    report = {
        "version": "phase7_final_repair_v3",
        "baseline": baseline,
        "best_candidate": best,
        "all_results": results,
        "failures": failures,
        "strict_validation_pass": strict_pass,
        "improved_under_selection_policy": improved,
        "max_text_characters": LIMIT,
        "normalization": "head_tail_lower_whitespace",
        "protected_hashes_verified": True,
        "test_predictions_performed": False,
        "independent_holdout_required": True,
        "production_approved": False,
        "elapsed_minutes": (time.time()-START)/60
    }

    save_json("FINAL_REPAIR_REPORT.json", report)

    print("\n" + "=" * 65)
    print("FINAL TEXT REPAIR REPORT")
    print("BEST MODEL:", best["name"] if best else "NONE")
    print("METRICS PASSED:",
          best["metrics_passed"] if best else 0, "/17")
    print("STRICT 90% GATE:", "PASS" if strict_pass else "FAIL")
    print("BASELINE IMPROVED:", improved)
    print("ORIGINAL HASHES: PASS")
    print("PRODUCTION CHANGED: NO")
    print("ELAPSED MINUTES:", round((time.time()-START)/60, 2))
    print("OUTPUT:", OUT)
    print("=" * 65)

except Exception:
    error = traceback.format_exc()
    (OUT / "fatal_error.txt").write_text(error, encoding="utf-8")
    print(error)
    raise
