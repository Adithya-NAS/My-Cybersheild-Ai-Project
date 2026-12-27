
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from phase7_11_url_domain_ngram_maxdf import (
    STRUCTURAL_FEATURE_ORDER,
    build_structural_matrix,
    _extract_domain,
)

BASE = Path(r"D:\my-app")
MODEL = BASE / "models" / "candidates" / "phase7_14" / "url"
DATA = BASE / "data" / "processed" / "phase6_8_training_ready" / "url"

BATCH_SIZE = 5000
LABEL_MAP = {"safe": 0, "phishing": 1}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    start = time.time()

    print("=" * 65)
    print("CYBER SHIELD AI - URL MODEL VERIFICATION")
    print("Phase 7.14 | Read-only evaluation")
    print("=" * 65)

    required = [
        MODEL / "url_classifier.pkl",
        MODEL / "char_vectorizer.pkl",
        MODEL / "domain_vectorizer.pkl",
        MODEL / "url_feature_names.pkl",
        MODEL / "label_map.pkl",
        MODEL / "selected_threshold.txt",
        MODEL / "training_metadata.json",
        DATA / "url_val.csv",
        DATA / "url_test.csv",
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    print("Required files: PASS", flush=True)

    metadata = json.loads(
        (MODEL / "training_metadata.json")
        .read_text(encoding="utf-8")
    )

    threshold = float(
        (MODEL / "selected_threshold.txt")
        .read_text().strip()
    )

    require(
        abs(threshold - 0.68) < 1e-9,
        "Unexpected threshold"
    )

    require(
        abs(
            threshold -
            metadata["url"]["selected_threshold"]
        ) < 1e-9,
        "Metadata threshold mismatch"
    )

    # Load only trusted, locally trained artifacts.
    clf = joblib.load(MODEL / "url_classifier.pkl")
    full_vec = joblib.load(MODEL / "char_vectorizer.pkl")
    domain_vec = joblib.load(MODEL / "domain_vectorizer.pkl")
    saved_features = joblib.load(MODEL / "url_feature_names.pkl")
    saved_map = joblib.load(MODEL / "label_map.pkl")

    require(
        saved_map == {"safe": 0, "phishing": 2},
        "Backend label map mismatch"
    )

    require(
        list(clf.classes_) == [0, 1],
        "Internal classifier label mismatch"
    )

    feature_names = (
        list(STRUCTURAL_FEATURE_ORDER)
        + [
            f"char_ngram:{g}"
            for g in full_vec.get_feature_names_out()
        ]
        + [
            f"domain_ngram:{g}"
            for g in domain_vec.get_feature_names_out()
        ]
    )

    require(
        len(STRUCTURAL_FEATURE_ORDER) == 43,
        "Structural feature count mismatch"
    )

    require(
        len(feature_names) == 8043,
        "Total feature count mismatch"
    )

    require(
        feature_names == list(saved_features),
        "Feature order mismatch"
    )

    require(
        clf.n_features_in_ == len(feature_names),
        "Classifier feature count mismatch"
    )

    require(
        clf.get_params()["scale_pos_weight"] == 5,
        "Scale pos weight mismatch"
    )

    print("Model compatibility: PASS")
    print("Feature order: PASS")
    print("Label mapping: PASS")
    print("Classifier:", type(clf).__name__)
    print("Total features:", len(feature_names))
    print("Threshold:", threshold)

    def predict_probability(urls):
        structural = build_structural_matrix(urls)
        full = full_vec.transform(urls)

        domains = [_extract_domain(u) for u in urls]
        domain = domain_vec.transform(domains)

        X = hstack([
            csr_matrix(structural),
            full,
            domain,
        ]).tocsr()

        require(
            X.shape == (len(urls), 8043),
            "Invalid feature matrix shape"
        )

        probabilities = clf.predict_proba(X)

        require(
            probabilities.shape == (len(urls), 2),
            "Invalid probability shape"
        )

        require(
            np.isfinite(probabilities).all(),
            "Non-finite probabilities"
        )

        return probabilities[:, 1]

    split_results = {}

    for split in ["val", "test"]:
        print("\n" + "=" * 65)
        print("EVALUATING:", split.upper(), flush=True)

        df = pd.read_csv(DATA / f"url_{split}.csv")

        require(
            {"url", "label"}.issubset(df.columns),
            "Required dataset columns missing"
        )

        require(
            set(df["label"].astype(str)) == set(LABEL_MAP),
            "Unexpected dataset labels"
        )

        urls = df["url"].astype(str).tolist()
        y = df["label"].map(LABEL_MAP).to_numpy(dtype=int)

        batches = []

        for offset in range(0, len(urls), BATCH_SIZE):
            end = min(offset + BATCH_SIZE, len(urls))

            prob = predict_probability(urls[offset:end])
            batches.append(prob)

            print(
                f"Processed {end:,}/{len(urls):,}",
                flush=True
            )

        probability = np.concatenate(batches)

        pred = np.where(
            probability >= threshold, 1, 0
        )

        acc = accuracy_score(y, pred)
        macro = f1_score(
            y, pred,
            labels=[0, 1],
            average="macro",
            zero_division=0
        )

        cm = confusion_matrix(y, pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        recall = tp / (tp + fn)
        fpr = fp / (fp + tn)

        print("\nSamples:", len(df))
        print(f"Accuracy:        {acc:.4%}")
        print(f"Macro F1:        {macro:.4%}")
        print(f"Phishing recall: {recall:.4%}")
        print(f"Benign FPR:      {fpr:.4%}")

        print("\nClassification report:")
        print(classification_report(
            y, pred,
            labels=[0, 1],
            target_names=["safe", "phishing"],
            digits=6,
            zero_division=0
        ))

        print("Confusion matrix:")
        print(cm)

        checks = {
            "Accuracy > 90%": acc > 0.90,
            "Macro F1 > 90%": macro > 0.90,
            "Phishing recall > 90%": recall > 0.90,
            "Benign FPR < 10%": fpr < 0.10,
        }

        print("\nMandatory target checks:")

        for name, passed in checks.items():
            print(
                name + ":",
                "PASS" if passed else "FAIL"
            )

        split_results[split] = all(checks.values())

    print("\n" + "=" * 65)
    print("GOOGLE URL REGRESSION CHECK")
    print("=" * 65)

    google_urls = [
        "google.com",
        "www.google.com",
        "https://google.com",
        "https://www.google.com",
        "https://google.com/",
        "https://www.google.com/",
        "http://www.google.com",
    ]

    google_probs = predict_probability(google_urls)
    google_pass = True

    for url, prob in zip(google_urls, google_probs):
        safe = bool(prob < threshold)
        google_pass = google_pass and safe

        print(
            f"{url}: probability={prob:.6f} "
            f"prediction={'SAFE' if safe else 'PHISHING'} "
            f"{'PASS' if safe else 'FAIL'}"
        )

    print("\n" + "=" * 65)
    print("FINAL VERIFICATION SUMMARY")

    print(
        "Validation targets:",
        "PASS" if split_results["val"] else "FAIL"
    )

    print(
        "Test targets:",
        "PASS" if split_results["test"] else "FAIL"
    )

    print(
        "Google regression:",
        "PASS" if google_pass else "FAIL"
    )

    print(
        "Overall candidate verification:",
        "PASS" if all(split_results.values())
        and google_pass else "FAIL"
    )

    print(f"Elapsed: {time.time() - start:.2f} seconds")
    print("No retraining performed.")
    print("No URLs visited.")
    print("No model or dataset files modified.")
    print("=" * 65)


if __name__ == "__main__":
    main()
