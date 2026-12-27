from pathlib import Path
from datetime import datetime
import hashlib
import json
import time
import warnings
import traceback
import gc
import os
import re
import unicodedata

import numpy as np
import pandas as pd
import joblib

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import ComplementNB
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix

ROOT = Path(r"D:\my-app")
DATA = ROOT / "data/processed/phase6_8_training_ready/text"
BASE = ROOT / "models/candidates/phase7_15_resumed_20261225_085958"

NEW = ROOT / (
    "data/candidates/phase7_33_refined_spam_20261225_170355/"
    "refined_spam_candidates.csv"
)

OUT = ROOT / "models/candidates/phase7_final_automated_v2"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN = DATA / "train/text_train.csv"
VAL = DATA / "val/text_val.csv"
TEST = DATA / "test/text_test.csv"

START = time.time()

LABELS = ["safe", "spam", "phishing", "scam"]
CLASSES = [0, 1, 2, 3]

AMBIGUOUS = {
    "zenodo_8339691_ceas_08",
    "zenodo_8339691_enron",
    "zenodo_8339691_ling",
    "zenodo_8339691_spamassasin",
    "zenodo_8339691_trec_05",
    "zenodo_8339691_trec_06",
    "zenodo_8339691_trec_07"
}

def log(message):
    elapsed = (time.time() - START) / 60
    line = f"[{elapsed:8.2f} min] {message}"
    print(line, flush=True)

    with (OUT / "execution.log").open(
        "a", encoding="utf-8"
    ) as f:
        f.write(line + "\n")

def sha(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()

def save_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )

    os.replace(tmp, path)

def save_model(path, model):
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(model, tmp, compress=3)
    os.replace(tmp, path)

def norm(value):
    return " ".join(
        str(value).lower().split()
    )

def template(value):
    value = norm(value)
    value = re.sub(
        r"https?://\S+|www\.\S+",
        " url ", value
    )
    value = re.sub(r"\d+", " number ", value)
    value = re.sub(r"[^\w\s]", " ", value)

    return " ".join(value.split())

def evaluate(y, pred):
    cm = confusion_matrix(
        y, pred, labels=CLASSES
    ).astype(float)

    tp = np.diag(cm)
    actual = cm.sum(axis=1)
    predicted = cm.sum(axis=0)

    p = np.divide(
        tp, predicted,
        out=np.zeros(4),
        where=predicted != 0
    )

    r = np.divide(
        tp, actual,
        out=np.zeros(4),
        where=actual != 0
    )

    f = np.divide(
        2*p*r, p+r,
        out=np.zeros(4),
        where=(p+r) != 0
    )

    result = {
        "accuracy": float(tp.sum()/cm.sum()),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "weighted_f1": float(
            np.average(f, weights=actual)
        )
    }

    for i, label in enumerate(LABELS):
        result[label+"_precision"] = float(p[i])
        result[label+"_recall"] = float(r[i])
        result[label+"_f1"] = float(f[i])

    return result

def rank(metrics):
    values = list(metrics.values())
    passed = sum(v >= 0.90 for v in values)

    return (
        passed == 17,
        min(values),
        passed,
        metrics["macro_f1"]
    )

def probabilities(model, features):
    assert list(model.classes_) == CLASSES

    p = model.predict_proba(features)

    assert np.isfinite(p).all()
    assert np.allclose(
        p.sum(axis=1), 1, atol=1e-5
    )

    return p

def train_or_resume(name, model, X, y, weights):
    path = OUT / (name + ".pkl")
    meta = OUT / (name + "_checkpoint.json")

    if path.exists() and meta.exists():

        info = json.loads(
            meta.read_text(encoding="utf-8")
        )

        if (
            info.get("model_sha256") == sha(path)
            and info.get("converged") is True
        ):
            log("RESUMING VERIFIED CHECKPOINT: " + name)
            return joblib.load(path)

    log("TRAINING: " + name)

    started = time.time()

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter(
            "always", ConvergenceWarning
        )

        model.fit(X, y, sample_weight=weights)

    converged = not any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    )

    save_model(path, model)

    save_json(meta, {
        "name": name,
        "converged": converged,
        "model_sha256": sha(path),
        "elapsed_seconds": time.time()-started
    })

    log(
        name + " COMPLETE; converged="
        + str(converged)
    )

    return model if converged else None

def main():

    log("FINAL TEXT IMPROVEMENT STARTED")

    protected = [
        TRAIN, VAL, TEST, NEW,
        BASE / "text_classifier.pkl",
        BASE / "word_vectorizer.pkl",
        BASE / "char_vectorizer.pkl",
        BASE / "label_map.pkl"
    ]

    hashes = {
        str(p): sha(p) for p in protected
    }

    config = {
        "version": "final_automated_v2",
        "input_hashes": hashes,
        "script_sha256": sha(Path(__file__)),
        "random_state": 42
    }

    config_path = OUT / "pipeline_config.json"

    if config_path.exists():

        previous = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        if previous != config:
            raise RuntimeError(
                "Checkpoint configuration changed. "
                "Use a new output directory."
            )

    else:
        save_json(config_path, config)

    log("INPUT HASH VERIFICATION COMPLETE")

    cols = ["text", "label_encoded", "label", "source"]

    train = pd.read_csv(
        TRAIN, usecols=cols,
        keep_default_na=False
    )

    val = pd.read_csv(
        VAL, usecols=cols,
        keep_default_na=False
    )

    new = pd.read_csv(
        NEW, usecols=["text"],
        keep_default_na=False
    )

    assert len(train) == 162302
    assert len(val) == 34779
    assert len(new) == 2747

    for df in [train, val]:
        assert (
            df["label_encoded"].map(
                dict(enumerate(LABELS))
            ) == df["label"]
        ).all()

    train["text"] = train["text"].map(norm)
    val["text"] = val["text"].map(norm)
    new["text"] = new["text"].map(norm)

    ambiguous_train = (
        train["source"].isin(AMBIGUOUS)
        & train["label"].eq("phishing")
    )

    ambiguous_val = (
        val["source"].isin(AMBIGUOUS)
        & val["label"].eq("phishing")
    )

    log(
        "Ambiguous training records: "
        + str(int(ambiguous_train.sum()))
    )

    # Keep the original validation benchmark.
    # A filtered subset is diagnostic only.
    clean_val_mask = (~ambiguous_val).to_numpy()

    yv = val["label_encoded"].to_numpy()

    train_texts = set(train["text"])
    val_texts = set(val["text"])

    test_texts = set()

    # Test content is used only for duplicate
    # exclusion. No test labels or predictions.
    for chunk in pd.read_csv(
        TEST,
        usecols=["text"],
        chunksize=10000,
        keep_default_na=False
    ):
        test_texts.update(chunk["text"].map(norm))

    new = new.drop_duplicates("text")

    new = new[
        new["text"].str.len().gt(0)
        & ~new["text"].isin(train_texts)
        & ~new["text"].isin(val_texts)
        & ~new["text"].isin(test_texts)
    ].copy()

    new_templates = set(
        new["text"].map(template)
    )

    overlapping_templates = set()

    for text in train_texts:
        t = template(text)
        if t in new_templates:
            overlapping_templates.add(t)

    for text in val_texts:
        t = template(text)
        if t in new_templates:
            overlapping_templates.add(t)

    for text in test_texts:
        t = template(text)
        if t in new_templates:
            overlapping_templates.add(t)

    new = new[
        ~new["text"].map(template).isin(
            overlapping_templates
        )
    ].copy()

    del train_texts, val_texts, test_texts
    gc.collect()

    log(
        "Eligible weak-label Spam candidates: "
        + str(len(new))
    )

    # Preserve all original records.
    # Compare two training policies:
    # A: ambiguous records downweighted.
    # B: ambiguous records excluded.

    extra = pd.DataFrame({
        "text": new["text"].tolist(),
        "label_encoded": 1,
        "label": "spam",
        "source": "super_sms_weak_label"
    })

    combined = pd.concat(
        [train, extra], ignore_index=True
    )

    y = combined["label_encoded"].to_numpy()

    weights = np.ones(len(combined))

    weights[
        np.flatnonzero(
            ambiguous_train.to_numpy()
        )
    ] = 0.25

    weights[len(train):] = 0.25

    policy_b = np.concatenate([
        (~ambiguous_train).to_numpy(),
        np.ones(len(extra), dtype=bool)
    ])

    save_json(OUT / "dataset_summary.json", {
        "original_train": len(train),
        "ambiguous_train": int(
            ambiguous_train.sum()
        ),
        "weak_spam_added": len(extra),
        "combined_train": len(combined),
        "policy_b_train": int(policy_b.sum()),
        "original_validation": len(val),
        "filtered_validation_diagnostic": int(
            clean_val_mask.sum()
        ),
        "weak_spam_weight": 0.25,
        "ambiguous_weight": 0.25,
        "original_labels_changed": False
    })

    log("DATASET PREPARATION COMPLETE")

    # Baseline uses its original feature pipeline.
    old_word = joblib.load(
        BASE / "word_vectorizer.pkl"
    )

    old_char = joblib.load(
        BASE / "char_vectorizer.pkl"
    )

    old_model = joblib.load(
        BASE / "text_classifier.pkl"
    )

    original_val_text = pd.read_csv(
        VAL, usecols=["text"],
        keep_default_na=False
    )["text"].map(
        lambda t: " ".join(str(t).lower().split())
    )

    Xold = hstack([
        old_word.transform(original_val_text),
        old_char.transform(original_val_text)
    ], format="csr", dtype=np.float32)

    baseline_p = probabilities(old_model, Xold)

    baseline_pred = np.argmax(
        baseline_p * [1,8,2,1], axis=1
    )

    baseline_metrics = evaluate(yv, baseline_pred)

    save_json(
        OUT / "baseline_metrics.json",
        baseline_metrics
    )

    if abs(
        baseline_metrics["accuracy"] - 0.9810805371
    ) > 0.0001:

        raise RuntimeError(
            "Baseline parity mismatch. "
            "Review normalization before continuing."
        )

    del Xold, old_word, old_char, old_model
    del original_val_text
    gc.collect()

    log("BASELINE PARITY PASS")


    from scipy.sparse import vstack

    log("LOADING EXISTING TF-IDF VECTORIZERS")

    word = joblib.load(
        BASE / "word_vectorizer.pkl"
    )

    char = joblib.load(
        BASE / "char_vectorizer.pkl"
    )

    def transform_batches(texts, name):
        blocks = []
        batch_size = 1000
        total = len(texts)

        for start in range(0, total, batch_size):
            batch = texts.iloc[start:start+batch_size]

            block = hstack([
                word.transform(batch),
                char.transform(batch)
            ], format="csr", dtype=np.float32)

            blocks.append(block)

            if start % 10000 == 0:
                log(
                    name + ": "
                    + str(min(start+batch_size,total))
                    + "/" + str(total)
                )

        result = vstack(
            blocks, format="csr", dtype=np.float32
        )

        del blocks
        gc.collect()

        return result

    X = transform_batches(
        combined["text"], "TRAIN FEATURES"
    )

    Xv = transform_batches(
        val["text"], "VALIDATION FEATURES"
    )

    save_model(
        OUT / "word_vectorizer.pkl", word
    )

    save_model(
        OUT / "char_vectorizer.pkl", char
    )

    log("FEATURE SHAPE: " + str(X.shape))

    predictions = {}
    failures = {}

    specifications = [
        (
            "lr_weighted",
            LogisticRegression(
                C=2,
                solver="saga",
                max_iter=500,
                tol=0.001,
                random_state=42
            ),
            False
        ),
        (
            "lr_balanced",
            LogisticRegression(
                C=2,
                solver="saga",
                class_weight="balanced",
                max_iter=500,
                tol=0.001,
                random_state=42
            ),
            False
        ),
        (
            "svc_calibrated",
            CalibratedClassifierCV(
                LinearSVC(
                    C=1,
                    class_weight="balanced",
                    dual="auto",
                    max_iter=10000,
                    random_state=42
                ),
                method="sigmoid",
                cv=3,
                ensemble=False,
                n_jobs=1
            ),
            False
        ),
        (
            "complement_nb",
            ComplementNB(alpha=0.5),
            False
        ),
        (
            "lr_filtered",
            LogisticRegression(
                C=2,
                solver="saga",
                max_iter=500,
                tol=0.001,
                random_state=42
            ),
            True
        )
    ]

    for name, estimator, filtered in specifications:

        try:

            if filtered:

                model = train_or_resume(
                    name, estimator,
                    X[policy_b],
                    y[policy_b],
                    weights[policy_b]
                )

            else:

                model = train_or_resume(
                    name, estimator,
                    X, y, weights
                )

            if model is not None:
                predictions[name] = probabilities(
                    model, Xv
                )
            else:
                failures[name] = "non_convergence"

            del model
            gc.collect()

        except Exception as exc:

            failures[name] = (
                type(exc).__name__
                + ": " + str(exc)[:300]
            )

            log("MODEL FAILED: " + name)

            gc.collect()

    save_json(
        OUT / "model_failures.json", failures
    )

    if not predictions:
        raise RuntimeError(
            "No valid candidate models completed."
        )

    log("VALIDATION OPTIMIZATION STARTED")

    best = None
    leaderboard = []

    def optimize(name, p, members, mixture):

        local_best = None

        for spam in [1,2,3,4,6,8,12,16]:
            for phishing in [0.5,1,1.5,2,3]:
                for scam in [0.75,1,1.5]:

                    decision = [
                        1, spam, phishing, scam
                    ]

                    pred = np.argmax(
                        p * decision, axis=1
                    )

                    m = evaluate(yv, pred)

                    if (
                        local_best is None
                        or rank(m) > rank(
                            local_best["metrics"]
                        )
                    ):

                        local_best = {
                            "name": name,
                            "members": members,
                            "mixture": mixture,
                            "decision_weights": decision,
                            "metrics": m,
                            "filtered_validation_diagnostic":
                                evaluate(
                                    yv[clean_val_mask],
                                    pred[clean_val_mask]
                                ),
                            "confusion_matrix":
                                confusion_matrix(
                                    yv, pred,
                                    labels=CLASSES
                                ).tolist()
                        }

        return local_best

    for name, p in predictions.items():

        candidate = optimize(
            name, p, [name], [1.0]
        )

        leaderboard.append(candidate)

        log(
            name + " macro F1: "
            + str(round(
                candidate["metrics"]["macro_f1"]
                * 100, 2
            ))
        )

    from itertools import combinations

    for a, b in combinations(predictions, 2):

        for alpha in [0.25, 0.5, 0.75]:

            p = (
                alpha * predictions[a]
                + (1-alpha) * predictions[b]
            )

            candidate = optimize(
                a + "+" + b,
                p,
                [a,b],
                [alpha, 1-alpha]
            )

            leaderboard.append(candidate)

    best = max(
        leaderboard,
        key=lambda item: rank(item["metrics"])
    )

    save_json(
        OUT / "leaderboard.json", leaderboard
    )

    passed = sum(
        v >= 0.90
        for v in best["metrics"].values()
    )

    improved = (
        rank(best["metrics"])
        > rank(baseline_metrics)
    )

    strict = passed == 17

    for path, expected in hashes.items():
        assert sha(Path(path)) == expected

    save_model(
        OUT / "label_map.pkl",
        joblib.load(BASE / "label_map.pkl")
    )

    report = {
        "baseline": baseline_metrics,
        "best_candidate": best,
        "metrics_passed": passed,
        "strict_validation_pass": strict,
        "improved_under_selection_policy": improved,
        "production_approved": False,
        "test_predictions_performed": False,
        "independent_holdout_required": True,
        "protected_hashes_verified": True,
        "model_failures": failures,
        "elapsed_minutes": (time.time()-START)/60
    }

    save_json(
        OUT / "FINAL_TEXT_REPORT.json", report
    )

    print("\n" + "="*70)
    print("FINAL TEXT MODEL IMPROVEMENT REPORT")
    print("="*70)

    print(
        f"{'METRIC':25} "
        f"{'BASELINE':>10} "
        f"{'CANDIDATE':>10}"
    )

    for key, value in best["metrics"].items():

        print(
            f"{key:25} "
            f"{baseline_metrics[key]*100:9.2f}% "
            f"{value*100:9.2f}%"
        )

    print("\nBEST MODEL:", best["name"])
    print("ENSEMBLE WEIGHTS:", best["mixture"])
    print("DECISION WEIGHTS:", best["decision_weights"])
    print("METRICS PASSED:", passed, "/ 17")
    print("STRICT GATE:", "PASS" if strict else "FAIL")
    print("BASELINE IMPROVED:", improved)
    print("FAILED MODELS:", list(failures))
    print("ELAPSED MINUTES:", round(
        (time.time()-START)/60, 2
    ))

    print("OUTPUT:", OUT)
    print("ORIGINAL FILE HASHES: PASS")
    print("PRODUCTION MODEL UNCHANGED")
    print("INDEPENDENT EVALUATION REQUIRED")
    print("="*70)

try:
    main()

except Exception:
    log("PIPELINE STOPPED SAFELY")

    with (OUT / "error.log").open(
        "a", encoding="utf-8"
    ) as f:
        f.write(traceback.format_exc())

    raise
