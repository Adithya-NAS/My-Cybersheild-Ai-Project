
import re
import gc
import json
import time
import hashlib
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/phase6_8_training_ready/text"

RUN = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = ROOT / "models/candidates" / f"phase7_15_{RUN}"

SEED = 42
CLASSES = [0, 1, 2, 3]
LABEL_MAP = {
    "safe": 0,
    "spam": 1,
    "phishing": 2,
    "scam": 3,
}

TARGET_F1 = 0.90
TARGET_ACC = 0.90
TARGET_SPAM = 0.80


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def normalize(text):
    return re.sub(
        r"\s+", " ", str(text).lower().strip()
    )


def load_split(split):
    path = DATA / split / f"text_{split}.csv"
    df = pd.read_csv(path)

    assert df["norm_text"].notna().all()
    assert df["label"].isin(LABEL_MAP).all()

    text = df["norm_text"].map(normalize)
    y = df["label_encoded"].astype(int).to_numpy()

    assert np.array_equal(
        y, df["label"].map(LABEL_MAP).to_numpy()
    )
    assert text.str.len().gt(0).all()

    print(
        split, len(df),
        df["label"].value_counts().to_dict(),
        flush=True
    )

    return text.tolist(), y


def predict(proba, weights):
    return np.argmax(
        proba * np.asarray(weights)[None, :],
        axis=1
    )


def metrics(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(
            y, pred, labels=CLASSES,
            average="macro", zero_division=0
        )),
        "spam_recall": float(recall_score(
            y, pred, labels=[1],
            average="macro", zero_division=0
        )),
        "confusion_matrix": confusion_matrix(
            y, pred, labels=CLASSES
        ).tolist(),
    }


def rank(m):
    eligible = (
        m["accuracy"] >= TARGET_ACC
        and m["spam_recall"] >= TARGET_SPAM
    )
    return int(eligible), m["macro_f1"]


def tune(proba, y):
    weights = np.ones(4)

    best = metrics(y, predict(proba, weights))

    grid = [
        0.10, 0.20, 0.35, 0.50,
        0.75, 1.0, 1.5, 2.0,
        3.0, 5.0, 8.0, 10.0
    ]

    for _ in range(3):
        changed = False

        for cls in [1, 3, 2]:
            selected = weights.copy()

            for value in grid:
                trial = weights.copy()
                trial[cls] = value

                m = metrics(y, predict(proba, trial))

                if rank(m) > rank(best):
                    best = m
                    selected = trial
                    changed = True

            weights = selected

        if not changed:
            break

    return weights, best


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )


def main():
    start = time.perf_counter()

    print("=" * 65)
    print("PHASE 7.15 - TEXT MACRO F1 IMPROVEMENT")
    print("=" * 65)

    paths = [
        DATA / s / f"text_{s}.csv"
        for s in ["train", "val", "test"]
    ]

    hashes = {str(p): sha256(p) for p in paths}

    OUT.mkdir(parents=True, exist_ok=False)

    tr, ytr = load_split("train")
    va, yva = load_split("val")

    assert len(tr) == 162302
    assert len(va) == 34779

    assert not set(tr).intersection(va), (
        "Normalized train/validation overlap"
    )

    print("\n[1] Building word features", flush=True)

    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=20000,
        min_df=2,
        sublinear_tf=True,
        lowercase=False,
        dtype=np.float32,
    )

    Xtr_word = word.fit_transform(tr)
    Xva_word = word.transform(va)

    print("\n[2] Building character features", flush=True)

    char = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=30000,
        min_df=3,
        sublinear_tf=True,
        lowercase=False,
        dtype=np.float32,
    )

    Xtr_char = char.fit_transform(tr)
    Xva_char = char.transform(va)

    Xtr = hstack(
        [Xtr_word, Xtr_char], format="csr"
    )

    Xva = hstack(
        [Xva_word, Xva_char], format="csr"
    )

    del Xtr_word, Xtr_char, Xva_word, Xva_char
    gc.collect()

    print("Training matrix:", Xtr.shape)
    print("Validation matrix:", Xva.shape)

    joblib.dump(word, OUT / "word_vectorizer.pkl")
    joblib.dump(char, OUT / "char_vectorizer.pkl")
    joblib.dump(LABEL_MAP, OUT / "label_map.pkl")

    configs = [
        (
            "logreg_balanced",
            LogisticRegression(
                C=2.0,
                solver="saga",
                max_iter=500,
                tol=0.001,
                class_weight="balanced",
                random_state=SEED,
            )
        ),
        (
            "logreg_unweighted",
            LogisticRegression(
                C=2.0,
                solver="saga",
                max_iter=500,
                tol=0.001,
                random_state=SEED,
            )
        ),
        (
            "calibrated_linearsvc",
            CalibratedClassifierCV(
                estimator=LinearSVC(
                    C=1.0,
                    class_weight="balanced",
                    dual="auto",
                    max_iter=5000,
                    random_state=SEED,
                ),
                method="sigmoid",
                cv=3,
                n_jobs=1,
                ensemble=False,
            )
        ),
    ]

    results = []
    best = None

    for name, model in configs:
        print("\nTraining:", name, flush=True)
        t = time.perf_counter()

        model.fit(Xtr, ytr)

        assert list(model.classes_) == CLASSES

        proba = model.predict_proba(Xva)

        raw = metrics(
            yva, np.argmax(proba, axis=1)
        )

        weights, tuned = tune(proba, yva)

        record = {
            "name": name,
            "raw_validation": raw,
            "tuned_validation": tuned,
            "decision_weights": weights.tolist(),
            "elapsed_seconds": round(
                time.perf_counter() - t, 2
            ),
        }

        print(json.dumps(record, indent=2))

        joblib.dump(model, OUT / f"{name}.pkl")

        results.append(record)

        save_json(
            OUT / "validation_checkpoint.json",
            results
        )

        if (
            best is None
            or rank(tuned) >
            rank(best["tuned_validation"])
        ):
            best = record

        gc.collect()

    print("\n[3] Validation selection")
    print("Selected:", best["name"])

    # Freeze model selection before evaluating test.
    save_json(OUT / "selected_validation.json", best)

    del configs, model, Xtr, Xva
    gc.collect()

    print("\n[4] Evaluating selected model on test")

    te, yte = load_split("test")

    assert len(te) == 34779
    assert not set(tr).intersection(te)
    assert not set(va).intersection(te)

    Xte = hstack([
        word.transform(te),
        char.transform(te)
    ], format="csr")

    selected = joblib.load(
        OUT / f"{best['name']}.pkl"
    )

    proba = selected.predict_proba(Xte)

    pred = predict(
        proba, best["decision_weights"]
    )

    test = metrics(yte, pred)

    print(json.dumps(test, indent=2))

    print(classification_report(
        yte, pred,
        labels=CLASSES,
        target_names=list(LABEL_MAP),
        digits=6,
        zero_division=0
    ))

    def passed(m):
        return (
            m["accuracy"] >= TARGET_ACC
            and m["macro_f1"] >= TARGET_F1
            and m["spam_recall"] >= TARGET_SPAM
        )

    unchanged = all(
        sha256(Path(p)) == h
        for p, h in hashes.items()
    )

    metadata = {
        "version": "7.15.0-candidate",
        "selected_model": best["name"],
        "feature_order": ["word", "char"],
        "n_features": Xte.shape[1],
        "decision_rule": "argmax(probability * weight)",
        "decision_weights": best["decision_weights"],
        "validation": best["tuned_validation"],
        "test": test,
        "validation_targets_pass": passed(
            best["tuned_validation"]
        ),
        "test_targets_pass": passed(test),
        "dataset_hashes": hashes,
        "datasets_unchanged": unchanged,
        "production_approved": False,
        "test_previously_exposed": True,
        "elapsed_seconds": round(
            time.perf_counter() - start, 2
        ),
    }

    joblib.dump(
        selected, OUT / "text_classifier.pkl"
    )

    save_json(
        OUT / "training_metadata.json", metadata
    )

    print("\n" + "=" * 65)
    print("FINAL PHASE 7.15 RESULT")
    print("=" * 65)

    print(json.dumps(metadata, indent=2))

    print("Saved candidate:", OUT)

    overall = (
        unchanged
        and metadata["validation_targets_pass"]
        and metadata["test_targets_pass"]
    )

    print("OVERALL:", "PASS" if overall else "FAIL")
    print("Production models untouched.")


if __name__ == "__main__":
    main()
