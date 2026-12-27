
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

BASE = Path(r"D:\my-app")
MODEL = BASE / "models" / "candidates" / "phase7_2"
DATA = BASE / "data" / "processed" / "phase6_8_training_ready" / "text"

LABELS = [0, 1, 2, 3]
NAMES = ["safe", "spam", "phishing", "scam"]
EXPECTED_MAP = dict(zip(NAMES, LABELS))


def norm_text(s):
    if s is None:
        return ""
    return re.sub(r"\s+", " ", str(s).lower().strip())


def apply_thresholds(proba, thresholds):
    predictions = []

    for row in proba:
        order = np.argsort(-row)
        chosen = int(order[0])

        for idx in order:
            idx = int(idx)
            if row[idx] >= thresholds[idx]:
                chosen = idx
                break

        predictions.append(chosen)

    return np.asarray(predictions, dtype=int)


def main():
    start = time.time()

    print("=" * 65)
    print("CYBER SHIELD AI - TEXT MODEL VERIFICATION")
    print("Phase 7.2 | Read-only evaluation")
    print("=" * 65)

    required = [
        MODEL / "text_classifier.pkl",
        MODEL / "text_vectorizer.pkl",
        MODEL / "label_map.pkl",
        MODEL / "training_metadata.json",
        DATA / "val" / "text_val.csv",
        DATA / "test" / "text_test.csv",
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    print("Required files: PASS", flush=True)

    with open(
        MODEL / "training_metadata.json",
        encoding="utf-8"
    ) as f:
        metadata = json.load(f)

    thresholds = np.array([
        metadata["text"]["thresholds"][f"class_{i}"]
        for i in LABELS
    ], dtype=float)

    # Load only trusted, locally trained model artifacts.
    clf = joblib.load(MODEL / "text_classifier.pkl")
    vectorizer = joblib.load(MODEL / "text_vectorizer.pkl")
    label_map = joblib.load(MODEL / "label_map.pkl")

    if label_map != EXPECTED_MAP:
        raise ValueError("Label mapping mismatch")

    if list(clf.classes_) != LABELS:
        raise ValueError("Classifier class order mismatch")

    if not hasattr(clf, "predict_proba"):
        raise TypeError("predict_proba unavailable")

    if len(vectorizer.vocabulary_) != clf.n_features_in_:
        raise ValueError("Model/vectorizer feature mismatch")

    print("Model compatibility checks: PASS")
    print("Classifier:", type(clf).__name__)
    print("Features:", clf.n_features_in_)
    print("Thresholds:", thresholds.tolist())

    all_match = True

    for split in ["val", "test"]:
        print("\n" + "=" * 65)
        print("EVALUATING:", split.upper(), flush=True)

        df = pd.read_csv(
            DATA / split / f"text_{split}.csv"
        )

        required_columns = {"norm_text", "label_encoded"}

        if not required_columns.issubset(df.columns):
            raise ValueError("Required CSV columns missing")

        if len(df) != 34779:
            raise ValueError(
                f"Unexpected row count: {len(df)}"
            )

        y = df["label_encoded"].astype(int).to_numpy()

        if set(y) != set(LABELS):
            raise ValueError("Unexpected dataset labels")

        texts = (
            df["norm_text"]
            .astype(str)
            .map(norm_text)
            .tolist()
        )

        X = vectorizer.transform(texts)
        proba = clf.predict_proba(X)

        if proba.shape != (len(df), 4):
            raise ValueError("Invalid probability shape")

        if not np.isfinite(proba).all():
            raise ValueError("Invalid probability values")

        pred = apply_thresholds(proba, thresholds)

        acc = accuracy_score(y, pred)
        macro = f1_score(
            y, pred, labels=LABELS,
            average="macro", zero_division=0
        )
        weighted = f1_score(
            y, pred, labels=LABELS,
            average="weighted", zero_division=0
        )

        cm = confusion_matrix(y, pred, labels=LABELS)
        spam_recall = cm[1, 1] / cm[1].sum()

        print("Samples:", len(df))
        print(f"Accuracy:    {acc:.4%}")
        print(f"Macro F1:    {macro:.4%}")
        print(f"Weighted F1: {weighted:.4%}")
        print(f"Spam recall: {spam_recall:.4%}")

        print("\nClassification report:")
        print(classification_report(
            y, pred,
            labels=LABELS,
            target_names=NAMES,
            digits=6,
            zero_division=0
        ))

        print("Confusion matrix:")
        print(cm)

        expected = metadata["text"]["metrics"][split]

        checks = {
            "Accuracy": abs(
                acc - expected["accuracy"]
            ) <= 1e-6,
            "Macro F1": abs(
                macro - expected["macro_f1"]
            ) <= 1e-6,
            "Weighted F1": abs(
                weighted - expected["weighted_f1"]
            ) <= 1e-6,
            "Confusion matrix": np.array_equal(
                cm, expected["confusion_matrix"]
            ),
        }

        print("\nMetadata comparison:")

        for name, passed in checks.items():
            print(
                name + ":",
                "PASS" if passed else "FAIL"
            )

        all_match = all_match and all(checks.values())

        print("\nTarget checks:")
        print(
            "Spam recall >= 80%:",
            "PASS" if spam_recall >= 0.80 else "FAIL"
        )
        print(
            "Macro F1 >= 90%:",
            "PASS" if macro >= 0.90 else "FAIL"
        )

    print("\n" + "=" * 65)
    print(
        "FINAL REPRODUCTION:",
        "PASS" if all_match else "FAIL"
    )
    print(f"Elapsed: {time.time() - start:.2f} seconds")
    print("No model or dataset files modified.")
    print("=" * 65)


if __name__ == "__main__":
    main()
