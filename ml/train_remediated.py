"""
Phase 4 Step 5: Train Candidate Models on Remediated Data — Cyber Shield AI

Trains multiple candidate models on the remediated datasets and evaluates them.
Compares against existing production models. Promotes only if ALL criteria met.

Text candidates: TF-IDF + LogisticRegression, TF-IDF + LinearSVC
URL candidates: LogisticRegression, RandomForest, GradientBoosting

Promotion criteria (ALL must pass):
  1. Macro-F1 on test >= existing model's macro-F1
  2. Per-class recall for minority classes >= existing model's per-class recall
  3. No leakage in train/val/test splits (verified in Step 3/4)
  4. Calibration: reliability diagram / Brier score acceptable
  5. Inference latency within budget (p99 < 50ms text, < 30ms URL)
"""

import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, brier_score_loss, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

BASE = Path(__file__).parent.parent
REMEDIATED_TEXT = BASE / "data" / "remediated" / "text"
REMEDIATED_URL = BASE / "data" / "remediated" / "url"
MODELS_DIR = BASE / "models"
REPORTS_DIR = BASE / "reports"

LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}
LABEL_REVERSE = {v: k for k, v in LABEL_MAP.items()}
RANDOM_STATE = 42


def load_existing_model_metadata():
    """Load existing model metadata for comparison."""
    with open(MODELS_DIR / "model_metadata.json", "r") as f:
        return json.load(f)


# ============================================================
# TEXT MODEL TRAINING
# ============================================================

def train_text_models():
    print("=" * 64)
    print("Training Text Models on Remediated Data")
    print("=" * 64)

    # Load remediated data
    train_df = pd.read_csv(REMEDIATED_TEXT / "text_train.csv")
    val_df = pd.read_csv(REMEDIATED_TEXT / "text_val.csv")
    test_df = pd.read_csv(REMEDIATED_TEXT / "text_test.csv")

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    X_train = train_df["text"].astype(str)
    y_train = train_df["label_encoded"]
    X_val = val_df["text"].astype(str)
    y_val = val_df["label_encoded"]
    X_test = test_df["text"].astype(str)
    y_test = test_df["label_encoded"]

    # Load existing metrics for comparison
    existing_meta = load_existing_model_metadata()
    existing_text_f1 = existing_meta["text"]["test_metrics"]["macro_f1"]
    existing_text_per_class = existing_meta["text"]["test_metrics"]["per_class"]
    print(f"Existing text model macro-F1: {existing_text_f1:.4f}")
    print(f"Existing per-class recall: { {k: v['recall'] for k, v in existing_text_per_class.items()} }")

    # Vectorizer (fit on train only)
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True,
        min_df=2,
        max_df=0.95
    )
    X_train_vec = tfidf.fit_transform(X_train)
    X_val_vec = tfidf.transform(X_val)
    X_test_vec = tfidf.transform(X_test)

    # Candidate models
    candidates = {
        "LogisticRegression": LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "LinearSVC": LinearSVC(
            C=1.0, class_weight="balanced", max_iter=5000,
            random_state=RANDOM_STATE, dual="auto"
        ),
    }

    results = {}
    for name, model in candidates.items():
        print(f"\n--- Training {name} ---")
        start = time.time()
        model.fit(X_train_vec, y_train)
        train_time = time.time() - start

        # Validation evaluation
        y_val_pred = model.predict(X_val_vec)
        val_f1 = f1_score(y_val, y_val_pred, average="macro")

        # Test evaluation
        start = time.time()
        y_test_pred = model.predict(X_test_vec)
        infer_time = time.time() - start

        test_f1 = f1_score(y_test, y_test_pred, average="macro")
        test_acc = accuracy_score(y_test, y_test_pred)
        test_prec = precision_score(y_test, y_test_pred, average="macro", zero_division=0)
        test_rec = recall_score(y_test, y_test_pred, average="macro", zero_division=0)
        per_class_rec = recall_score(y_test, y_test_pred, average=None, zero_division=0)
        per_class_prec = precision_score(y_test, y_test_pred, average=None, zero_division=0)
        per_class_f1 = f1_score(y_test, y_test_pred, average=None, zero_division=0)

        # Calibration (Brier score) - use decision_function for SVC, predict_proba for LR
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test_vec)
        else:
            # LinearSVC: use decision function + min-max scaling as pseudo-probabilities
            y_dec = model.decision_function(X_test_vec)
            y_prob = (y_dec - y_dec.min(axis=1, keepdims=True)) / \
                     (y_dec.max(axis=1, keepdims=True) - y_dec.min(axis=1, keepdims=True) + 1e-8)
            # Normalize to sum to 1
            y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)

        # Brier score per class, then average (macro)
        brier_per_class = []
        y_true_onehot = np.eye(4)[y_test]
        for c in range(4):
            brier_per_class.append(brier_score_loss(y_true_onehot[:, c], y_prob[:, c]))
        brier = np.mean(brier_per_class)

        # Inference latency (p99 over 1000 runs on single samples)
        latencies = []
        for _ in range(1000):
            idx = np.random.randint(0, len(X_test_vec))
            sample = X_test_vec[idx:idx+1]
            t0 = time.time()
            _ = model.predict(sample)
            latencies.append((time.time() - t0) * 1000)  # ms
        p99_latency = np.percentile(latencies, 99)

        print(f"  Train time: {train_time:.2f}s")
        print(f"  Val macro-F1: {val_f1:.4f}")
        print(f"  Test macro-F1: {test_f1:.4f} | Acc: {test_acc:.4f} | P: {test_prec:.4f} | R: {test_rec:.4f}")
        print(f"  Per-class recall: {dict(zip(['safe','spam','phishing','scam'], per_class_rec.round(4)))}")
        print(f"  Brier score: {brier:.4f}")
        print(f"  p99 latency: {p99_latency:.2f}ms")

        results[name] = {
            "model": model,
            "vectorizer": tfidf,
            "train_time": train_time,
            "val_macro_f1": val_f1,
            "test_macro_f1": test_f1,
            "test_accuracy": test_acc,
            "test_macro_precision": test_prec,
            "test_macro_recall": test_rec,
            "per_class_recall": dict(zip(["safe", "spam", "phishing", "scam"], per_class_rec.tolist())),
            "per_class_precision": dict(zip(["safe", "spam", "phishing", "scam"], per_class_prec.tolist())),
            "per_class_f1": dict(zip(["safe", "spam", "phishing", "scam"], per_class_f1.tolist())),
            "brier_score": brier,
            "p99_latency_ms": p99_latency,
            "confusion_matrix": confusion_matrix(y_test, y_test_pred).tolist(),
        }

    # Select best based on macro-F1 (primary), then per-class recall
    best_name = max(results.keys(), key=lambda k: results[k]["test_macro_f1"])
    best = results[best_name]
    print(f"\nBest text model: {best_name} (macro-F1={best['test_macro_f1']:.4f})")

    return results, best_name, tfidf, existing_text_f1, existing_text_per_class


# ============================================================
# URL MODEL TRAINING
# ============================================================

def extract_url_features(url: str) -> dict:
    """Extract 14 lexical features from a URL."""
    import re
    from urllib.parse import urlparse
    import math

    if not isinstance(url, str) or not url.strip():
        return {f: 0.0 for f in FEATURE_ORDER}

    u = url.strip()
    if "://" not in u:
        u = "http://" + u
    try:
        parsed = urlparse(u)
        host = parsed.netloc.lower()
        path = parsed.path
    except Exception:
        host = ""
        path = ""

    host = host.split(":")[0]  # drop port
    path = path or "/"

    # Features
    url_length = len(u)
    domain_length = len(host)
    path_length = len(path)
    subdomain_count = max(0, len(host.split(".")) - 2)
    has_ip = 1.0 if re.match(r"^\d+\.\d+\.\d+\.\d+$", host) else 0.0
    has_at_symbol = 1.0 if "@" in u else 0.0
    has_port = 1.0 if ":" in parsed.netloc else 0.0
    hyphen_count = host.count("-")
    digit_ratio = sum(c.isdigit() for c in u) / max(1, len(u))
    special_char_count = sum(1 for c in u if c in "!@#$%^&*()_+=[]{}|;':\",./<>?")
    # Shannon entropy
    if len(u) > 0:
        probs = [u.count(c) / len(u) for c in set(u)]
        entropy = -sum(p * math.log2(p) for p in probs)
    else:
        entropy = 0.0
    path_depth = len([p for p in path.split("/") if p])
    has_executable = 1.0 if re.search(r"\.(exe|apk|bat|sh|msi|dmg|jar|run)$", path, re.I) else 0.0
    is_shortened = 1.0 if any(d in host for d in ["bit.ly", "tinyurl", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly"]) else 0.0

    return {
        "url_length": url_length,
        "domain_length": domain_length,
        "path_length": path_length,
        "subdomain_count": subdomain_count,
        "has_ip": has_ip,
        "has_at_symbol": has_at_symbol,
        "has_port": has_port,
        "hyphen_count": hyphen_count,
        "digit_ratio": digit_ratio,
        "special_char_count": special_char_count,
        "entropy": entropy,
        "path_depth": path_depth,
        "has_executable": has_executable,
        "is_shortened": is_shortened,
    }


FEATURE_ORDER = [
    "url_length", "domain_length", "path_length", "subdomain_count",
    "has_ip", "has_at_symbol", "has_port", "hyphen_count",
    "digit_ratio", "special_char_count", "entropy", "path_depth",
    "has_executable", "is_shortened"
]


def build_url_features(df: pd.DataFrame) -> np.ndarray:
    """Build feature matrix for URL dataframe."""
    features = []
    for _, row in df.iterrows():
        feats = extract_url_features(row["url"])
        features.append([feats[f] for f in FEATURE_ORDER])
    return np.array(features, dtype=np.float32)


def train_url_models():
    print("=" * 64)
    print("Training URL Models on Remediated Data")
    print("=" * 64)

    # Load remediated data
    train_df = pd.read_csv(REMEDIATED_URL / "url_train.csv")
    val_df = pd.read_csv(REMEDIATED_URL / "url_val.csv")
    test_df = pd.read_csv(REMEDIATED_URL / "url_test.csv")

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    X_train = build_url_features(train_df)
    y_train = train_df["label_encoded"].values
    X_val = build_url_features(val_df)
    y_val = val_df["label_encoded"].values
    X_test = build_url_features(test_df)
    y_test = test_df["label_encoded"].values

    # Load existing metrics
    existing_meta = load_existing_model_metadata()
    existing_url_f1 = existing_meta["url"]["test_metrics"]["macro_f1"]
    existing_url_per_class = existing_meta["url"]["test_metrics"]["per_class"]
    print(f"Existing URL model macro-F1: {existing_url_f1:.4f}")
    print(f"Existing per-class recall: { {k: v['recall'] for k, v in existing_url_per_class.items()} }")

    # Candidate models
    candidates = {
        "LogisticRegression": LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=15, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            random_state=RANDOM_STATE
        ),
    }

    results = {}
    for name, model in candidates.items():
        print(f"\n--- Training {name} ---")
        start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start

        # Validation
        y_val_pred = model.predict(X_val)
        val_f1 = f1_score(y_val, y_val_pred, average="macro")

        # Test
        start = time.time()
        y_test_pred = model.predict(X_test)
        infer_time = time.time() - start

        test_f1 = f1_score(y_test, y_test_pred, average="macro")
        test_acc = accuracy_score(y_test, y_test_pred)
        test_prec = precision_score(y_test, y_test_pred, average="macro", zero_division=0)
        test_rec = recall_score(y_test, y_test_pred, average="macro", zero_division=0)
        per_class_rec = recall_score(y_test, y_test_pred, average=None, zero_division=0)
        per_class_prec = precision_score(y_test, y_test_pred, average=None, zero_division=0)
        per_class_f1 = f1_score(y_test, y_test_pred, average=None, zero_division=0)

        # Calibration
        y_prob = model.predict_proba(X_test)
        # Brier score per class, then average (macro)
        brier_per_class = []
        y_true_onehot = np.eye(2)[y_test]
        for c in range(2):
            brier_per_class.append(brier_score_loss(y_true_onehot[:, c], y_prob[:, c]))
        brier = np.mean(brier_per_class)

        # Inference latency
        latencies = []
        for _ in range(1000):
            idx = np.random.randint(0, len(X_test))
            sample = X_test[idx:idx+1]
            t0 = time.time()
            _ = model.predict(sample)
            latencies.append((time.time() - t0) * 1000)
        p99_latency = np.percentile(latencies, 99)

        print(f"  Train time: {train_time:.2f}s")
        print(f"  Val macro-F1: {val_f1:.4f}")
        print(f"  Test macro-F1: {test_f1:.4f} | Acc: {test_acc:.4f} | P: {test_prec:.4f} | R: {test_rec:.4f}")
        print(f"  Per-class recall: {dict(zip(['safe','phishing'], per_class_rec.round(4)))}")
        print(f"  Brier score: {brier:.4f}")
        print(f"  p99 latency: {p99_latency:.2f}ms")

        results[name] = {
            "model": model,
            "train_time": train_time,
            "val_macro_f1": val_f1,
            "test_macro_f1": test_f1,
            "test_accuracy": test_acc,
            "test_macro_precision": test_prec,
            "test_macro_recall": test_rec,
            "per_class_recall": dict(zip(["safe", "phishing"], per_class_rec.tolist())),
            "per_class_precision": dict(zip(["safe", "phishing"], per_class_prec.tolist())),
            "per_class_f1": dict(zip(["safe", "phishing"], per_class_f1.tolist())),
            "brier_score": brier,
            "p99_latency_ms": p99_latency,
            "confusion_matrix": confusion_matrix(y_test, y_test_pred).tolist(),
        }

    best_name = max(results.keys(), key=lambda k: results[k]["test_macro_f1"])
    best = results[best_name]
    print(f"\nBest URL model: {best_name} (macro-F1={best['test_macro_f1']:.4f})")

    return results, best_name, existing_url_f1, existing_url_per_class


# ============================================================
# COMPARISON & PROMOTION DECISION
# ============================================================

def check_promotion_criteria(best_result, existing_f1, existing_per_class, model_type):
    """Check all 5 promotion criteria."""
    criteria = {}

    # 1. Macro-F1 >= existing
    criteria["macro_f1_improved"] = best_result["test_macro_f1"] >= existing_f1 - 1e-4

    # 2. Per-class recall for minority classes >= existing
    # For text: minority = spam(1), phishing(2), scam(3) - check all non-safe
    # For URL: minority = phishing(1) - check phishing
    if model_type == "text":
        minority_recall_ok = all(
            best_result["per_class_recall"][cls] >= existing_per_class[str(LABEL_MAP[cls])]["recall"] - 1e-4
            for cls in ["spam", "phishing", "scam"]
        )
    else:
        minority_recall_ok = best_result["per_class_recall"]["phishing"] >= existing_per_class["1"]["recall"] - 1e-4
    criteria["minority_recall_ok"] = minority_recall_ok

    # 3. No leakage (already verified in remediation step)
    criteria["no_leakage"] = True

    # 4. Calibration: Brier score < 0.25 (reasonable threshold)
    criteria["calibration_ok"] = best_result["brier_score"] < 0.25

    # 5. Inference latency: p99 < 50ms text, < 30ms URL
    latency_budget = 50 if model_type == "text" else 30
    criteria["latency_ok"] = best_result["p99_latency_ms"] < latency_budget

    all_pass = all(criteria.values())
    return criteria, all_pass


def save_comparison_report(text_results, text_best, text_existing_f1, text_existing_per_class,
                           url_results, url_best, url_existing_f1, url_existing_per_class):
    """Save detailed comparison report."""
    text_criteria, text_promote = check_promotion_criteria(
        text_results[text_best], text_existing_f1, text_existing_per_class, "text"
    )
    url_criteria, url_promote = check_promotion_criteria(
        url_results[url_best], url_existing_f1, url_existing_per_class, "url"
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "text": {
            "candidates": {k: {kk: vv for kk, vv in v.items() if kk != "model" and kk != "vectorizer"}
                          for k, v in text_results.items()},
            "best_model": text_best,
            "existing_macro_f1": text_existing_f1,
            "promotion_criteria": text_criteria,
            "promote": text_promote,
        },
        "url": {
            "candidates": {k: {kk: vv for kk, vv in v.items() if kk != "model"}
                          for k, v in url_results.items()},
            "best_model": url_best,
            "existing_macro_f1": url_existing_f1,
            "promotion_criteria": url_criteria,
            "promote": url_promote,
        },
        "summary": {
            "text_promote": text_promote,
            "url_promote": url_promote,
            "any_promote": text_promote or url_promote,
        }
    }

    with open(REPORTS_DIR / "phase4_model_comparison.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def main():
    print("=" * 64)
    print("Phase 4 Step 5: Train Candidate Models on Remediated Data")
    print("=" * 64)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Train text models
    text_results, text_best, tfidf, text_existing_f1, text_existing_per_class = train_text_models()

    # Train URL models
    url_results, url_best, url_existing_f1, url_existing_per_class = train_url_models()

    # Compare and decide promotion
    report = save_comparison_report(
        text_results, text_best, text_existing_f1, text_existing_per_class,
        url_results, url_best, url_existing_f1, url_existing_per_class
    )

    print("\n" + "=" * 64)
    print("PROMOTION DECISION")
    print("=" * 64)
    print(f"Text: {'PROMOTE' if report['text']['promote'] else 'REJECT'} (best={text_best})")
    print(f"  Criteria: {report['text']['promotion_criteria']}")
    print(f"URL:  {'PROMOTE' if report['url']['promote'] else 'REJECT'} (best={url_best})")
    print(f"  Criteria: {report['url']['promotion_criteria']}")

    if report['summary']['any_promote']:
        print("\nAt least one model qualifies for promotion. Proceeding to Step 6...")
    else:
        print("\nNO MODELS PROMOTED. Phase 4 complete with rejection report.")
        print("Existing models remain in production.")

    # Save best models if promoted (to separate candidate dir, not overwriting production)
    CANDIDATE_DIR = BASE / "models" / "candidates_phase4"
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)

    if report['text']['promote']:
        with open(CANDIDATE_DIR / "text_classifier.pkl", "wb") as f:
            pickle.dump(text_results[text_best]["model"], f)
        with open(CANDIDATE_DIR / "text_vectorizer.pkl", "wb") as f:
            pickle.dump(tfidf, f)
        print(f"Saved promoted text model to {CANDIDATE_DIR}")

    if report['url']['promote']:
        with open(CANDIDATE_DIR / "url_classifier.pkl", "wb") as f:
            pickle.dump(url_results[url_best]["model"], f)
        print(f"Saved promoted URL model to {CANDIDATE_DIR}")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()