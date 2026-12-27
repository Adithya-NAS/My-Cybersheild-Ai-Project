"""
Phase 4 Step 5: Controlled Model Training — Cyber Shield AI

Strict rules:
- NEVER overwrite existing models in models/
- Save all candidates to models/candidates/phase4/
- Train independently on verified remediated splits
- Fit preprocessing only on train split
- Use validation for model selection
- Test split untouched until final evaluation
- Comprehensive metrics + overfitting check
- No backend/frontend changes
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
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
from sklearn.svm import LinearSVC

BASE = Path(__file__).parent.parent
REMEDIATED_TEXT = BASE / "data" / "remediated" / "text"
REMEDIATED_URL = BASE / "data" / "remediated" / "url"
MODELS_DIR = BASE / "models"
CANDIDATE_DIR = MODELS_DIR / "candidates" / "phase4"
REPORTS_DIR = BASE / "reports"

LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}
LABEL_REVERSE = {v: k for k, v in LABEL_MAP.items()}
RANDOM_STATE = 42
TEXT_CLASSES = ["safe", "spam", "phishing", "scam"]
URL_CLASSES = ["safe", "phishing"]

# URL feature extraction (identical to production ml_models.py)
FEATURE_ORDER = [
    "url_length", "domain_length", "path_length", "subdomain_count",
    "has_ip", "has_at_symbol", "has_port", "hyphen_count",
    "digit_ratio", "special_char_count", "entropy", "path_depth",
    "has_executable", "is_shortened"
]


def extract_url_features(url: str) -> dict:
    import re, math
    from urllib.parse import urlparse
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
        host, path = "", ""
    host = host.split(":")[0]
    path = path or "/"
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
    if len(u) > 0:
        probs = [u.count(c) / len(u) for c in set(u)]
        entropy = -sum(p * math.log2(p) for p in probs)
    else:
        entropy = 0.0
    path_depth = len([p for p in path.split("/") if p])
    has_executable = 1.0 if re.search(r"\.(exe|apk|bat|sh|msi|dmg|jar|run)$", path, re.I) else 0.0
    is_shortened = 1.0 if any(d in host for d in ["bit.ly", "tinyurl", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly"]) else 0.0
    return {
        "url_length": url_length, "domain_length": domain_length,
        "path_length": path_length, "subdomain_count": subdomain_count,
        "has_ip": has_ip, "has_at_symbol": has_at_symbol, "has_port": has_port,
        "hyphen_count": hyphen_count, "digit_ratio": digit_ratio,
        "special_char_count": special_char_count, "entropy": entropy,
        "path_depth": path_depth, "has_executable": has_executable,
        "is_shortened": is_shortened,
    }


def build_url_features(df):
    features = []
    for _, row in df.iterrows():
        feats = extract_url_features(row["url"])
        features.append([feats[f] for f in FEATURE_ORDER])
    return np.array(features, dtype=np.float32)


def evaluate_model(y_true, y_pred, classes):
    """Comprehensive evaluation metrics."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    per_class_prec = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_class_rec = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=classes, zero_division=0, output_dict=True)
    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "per_class_precision": {classes[i]: float(per_class_prec[i]) for i in range(len(classes))},
        "per_class_recall": {classes[i]: float(per_class_rec[i]) for i in range(len(classes))},
        "per_class_f1": {classes[i]: float(per_class_f1[i]) for i in range(len(classes))},
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def train_text_models():
    print("=" * 70)
    print("TEXT MODEL TRAINING — Phase 4 Step 5")
    print("=" * 70)

    # Load verified splits
    train_df = pd.read_csv(REMEDIATED_TEXT / "text_train.csv")
    val_df = pd.read_csv(REMEDIATED_TEXT / "text_val.csv")
    test_df = pd.read_csv(REMEDIATED_TEXT / "text_test.csv")

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"Train labels: {train_df['label'].value_counts().to_dict()}")

    X_train_raw = train_df["text"].astype(str)
    y_train = train_df["label_encoded"].values
    X_val_raw = val_df["text"].astype(str)
    y_val = val_df["label_encoded"].values
    X_test_raw = test_df["text"].astype(str)
    y_test = test_df["label_encoded"].values

    # Existing model metrics for comparison
    with open(MODELS_DIR / "model_metadata.json", "r") as f:
        existing_meta = json.load(f)
    existing_text_f1 = existing_meta["text"]["test_metrics"]["macro_f1"]
    existing_text_per_class = existing_meta["text"]["test_metrics"]["per_class"]
    print(f"\nExisting text model macro-F1: {existing_text_f1:.4f}")

    # Fit TF-IDF vectorizer on train only
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True,
        min_df=2,
        max_df=0.95
    )
    X_train_vec = tfidf.fit_transform(X_train_raw)
    X_val_vec = tfidf.transform(X_val_raw)
    X_test_vec = tfidf.transform(X_test_raw)
    print(f"TF-IDF vocabulary size: {len(tfidf.vocabulary_)}")

    # Candidate models
    candidates = {
        "LogisticRegression": {
            "model": LogisticRegression(
                C=1.0, max_iter=1000, class_weight="balanced",
                random_state=RANDOM_STATE
            ),
            "config": {"C": 1.0, "max_iter": 1000, "class_weight": "balanced", "random_state": RANDOM_STATE},
        },
        "LinearSVC": {
            "model": LinearSVC(
                C=1.0, class_weight="balanced", max_iter=5000,
                random_state=RANDOM_STATE, dual="auto"
            ),
            "config": {"C": 1.0, "max_iter": 5000, "class_weight": "balanced", "random_state": RANDOM_STATE, "dual": "auto"},
        },
    }

    results = {}
    for name, cand in candidates.items():
        print(f"\n--- Training {name} ---")
        model = cand["model"]
        start = time.time()
        model.fit(X_train_vec, y_train)
        train_time = time.time() - start

        # Validation evaluation (for model selection)
        y_val_pred = model.predict(X_val_vec)
        val_metrics = evaluate_model(y_val, y_val_pred, TEXT_CLASSES)

        # Test evaluation (final, only done once per model)
        y_test_pred = model.predict(X_test_vec)
        test_metrics = evaluate_model(y_test, y_test_pred, TEXT_CLASSES)

        # Overfitting check: train vs val gap
        y_train_pred = model.predict(X_train_vec)
        train_acc = accuracy_score(y_train, y_train_pred)
        val_acc = val_metrics["accuracy"]
        overfit_gap = train_acc - val_acc

        print(f"  Train time: {train_time:.2f}s")
        print(f"  Train acc: {train_acc:.4f} | Val acc: {val_acc:.4f} | Gap: {overfit_gap:.4f}")
        print(f"  Val macro-F1: {val_metrics['macro_f1']:.4f}")
        print(f"  Test macro-F1: {test_metrics['macro_f1']:.4f} | Acc: {test_metrics['accuracy']:.4f}")
        print(f"  Per-class test F1: {test_metrics['per_class_f1']}")
        print(f"  Per-class test recall: {test_metrics['per_class_recall']}")

        results[name] = {
            "model": model,
            "config": cand["config"],
            "train_time_seconds": train_time,
            "train_accuracy": float(train_acc),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "overfit_gap": float(overfit_gap),
        }

    # Model selection based on validation macro-F1
    best_name = max(results.keys(), key=lambda k: results[k]["val_metrics"]["macro_f1"])
    best = results[best_name]
    print(f"\nBest text model (by val macro-F1): {best_name} (val F1={best['val_metrics']['macro_f1']:.4f})")

    # Save candidate models
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    text_dir = CANDIDATE_DIR / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    with open(text_dir / "text_classifier.pkl", "wb") as f:
        pickle.dump(best["model"], f)
    with open(text_dir / "text_vectorizer.pkl", "wb") as f:
        pickle.dump(tfidf, f)
    print(f"Saved text candidate to {text_dir}")

    # Build report data
    report = {
        "phase": "Phase 4 Step 5",
        "task": "Text Model Training",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": str(REMEDIATED_TEXT / "text_train.csv"),
            "train_records": len(train_df),
            "val_records": len(val_df),
            "test_records": len(test_df),
            "train_class_distribution": train_df["label"].value_counts().to_dict(),
            "val_class_distribution": val_df["label"].value_counts().to_dict(),
            "test_class_distribution": test_df["label"].value_counts().to_dict(),
            "leakage_verified": True,
        },
        "preprocessing": {
            "vectorizer": "TfidfVectorizer",
            "ngram_range": [1, 2],
            "max_features": 10000,
            "sublinear_tf": True,
            "min_df": 2,
            "max_df": 0.95,
            "vocabulary_size": len(tfidf.vocabulary_),
            "fit_on": "train_only",
        },
        "random_seed": RANDOM_STATE,
        "candidates": {
            k: {
                "config": v["config"],
                "train_time_seconds": v["train_time_seconds"],
                "train_accuracy": v["train_accuracy"],
                "val_metrics": v["val_metrics"],
                "test_metrics": v["test_metrics"],
                "overfit_gap": v["overfit_gap"],
            } for k, v in results.items()
        },
        "best_model": best_name,
        "best_model_path": str(text_dir / "text_classifier.pkl"),
        "existing_model_comparison": {
            "existing_macro_f1": existing_text_f1,
            "existing_per_class": existing_text_per_class,
            "candidate_macro_f1": best["test_metrics"]["macro_f1"],
            "candidate_per_class": best["test_metrics"]["per_class_f1"],
        },
        "warnings": [
            "Minority classes (spam=486, scam=1068 in full) are underrepresented",
            "Test metrics alone do not imply production readiness",
        ],
    }

    with open(REPORTS_DIR / "PHASE4_STEP5_TEXT_TRAINING_REPORT.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return results, best_name, report


def train_url_models():
    print("\n" + "=" * 70)
    print("URL MODEL TRAINING — Phase 4 Step 5")
    print("=" * 70)

    train_df = pd.read_csv(REMEDIATED_URL / "url_train.csv")
    val_df = pd.read_csv(REMEDIATED_URL / "url_val.csv")
    test_df = pd.read_csv(REMEDIATED_URL / "url_test.csv")

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"Train labels: {train_df['label'].value_counts().to_dict()}")

    X_train = build_url_features(train_df)
    y_train = train_df["label_encoded"].values
    X_val = build_url_features(val_df)
    y_val = val_df["label_encoded"].values
    X_test = build_url_features(test_df)
    y_test = test_df["label_encoded"].values

    with open(MODELS_DIR / "model_metadata.json", "r") as f:
        existing_meta = json.load(f)
    existing_url_f1 = existing_meta["url"]["test_metrics"]["macro_f1"]
    existing_url_per_class = existing_meta["url"]["test_metrics"]["per_class"]
    print(f"\nExisting URL model macro-F1: {existing_url_f1:.4f}")

    candidates = {
        "LogisticRegression": {
            "model": LogisticRegression(
                C=1.0, max_iter=1000, class_weight="balanced",
                random_state=RANDOM_STATE
            ),
            "config": {"C": 1.0, "max_iter": 1000, "class_weight": "balanced", "random_state": RANDOM_STATE},
        },
        "RandomForest": {
            "model": RandomForestClassifier(
                n_estimators=200, max_depth=15, class_weight="balanced",
                random_state=RANDOM_STATE, n_jobs=-1
            ),
            "config": {"n_estimators": 200, "max_depth": 15, "class_weight": "balanced", "random_state": RANDOM_STATE},
        },
        "GradientBoosting": {
            "model": GradientBoostingClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.1,
                random_state=RANDOM_STATE
            ),
            "config": {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.1, "random_state": RANDOM_STATE},
        },
    }

    results = {}
    for name, cand in candidates.items():
        print(f"\n--- Training {name} ---")
        model = cand["model"]
        start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start

        y_val_pred = model.predict(X_val)
        val_metrics = evaluate_model(y_val, y_val_pred, URL_CLASSES)

        y_test_pred = model.predict(X_test)
        test_metrics = evaluate_model(y_test, y_test_pred, URL_CLASSES)

        y_train_pred = model.predict(X_train)
        train_acc = accuracy_score(y_train, y_train_pred)
        val_acc = val_metrics["accuracy"]
        overfit_gap = train_acc - val_acc

        print(f"  Train time: {train_time:.2f}s")
        print(f"  Train acc: {train_acc:.4f} | Val acc: {val_acc:.4f} | Gap: {overfit_gap:.4f}")
        print(f"  Val macro-F1: {val_metrics['macro_f1']:.4f}")
        print(f"  Test macro-F1: {test_metrics['macro_f1']:.4f} | Acc: {test_metrics['accuracy']:.4f}")
        print(f"  Per-class test F1: {test_metrics['per_class_f1']}")
        print(f"  Per-class test recall: {test_metrics['per_class_recall']}")

        results[name] = {
            "model": model,
            "config": cand["config"],
            "train_time_seconds": train_time,
            "train_accuracy": float(train_acc),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "overfit_gap": float(overfit_gap),
        }

    best_name = max(results.keys(), key=lambda k: results[k]["val_metrics"]["macro_f1"])
    best = results[best_name]
    print(f"\nBest URL model (by val macro-F1): {best_name} (val F1={best['val_metrics']['macro_f1']:.4f})")

    url_dir = CANDIDATE_DIR / "url"
    url_dir.mkdir(parents=True, exist_ok=True)
    with open(url_dir / "url_classifier.pkl", "wb") as f:
        pickle.dump(best["model"], f)
    print(f"Saved URL candidate to {url_dir}")

    report = {
        "phase": "Phase 4 Step 5",
        "task": "URL Model Training",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": str(REMEDIATED_URL / "url_train.csv"),
            "train_records": len(train_df),
            "val_records": len(val_df),
            "test_records": len(test_df),
            "train_class_distribution": train_df["label"].value_counts().to_dict(),
            "val_class_distribution": val_df["label"].value_counts().to_dict(),
            "test_class_distribution": test_df["label"].value_counts().to_dict(),
            "leakage_verified": True,
            "imbalance_ratio": "5:1 (phishing:safe)",
        },
        "preprocessing": {
            "features": FEATURE_ORDER,
            "num_features": len(FEATURE_ORDER),
            "fit_on": "train_only",
        },
        "random_seed": RANDOM_STATE,
        "candidates": {
            k: {
                "config": v["config"],
                "train_time_seconds": v["train_time_seconds"],
                "train_accuracy": v["train_accuracy"],
                "val_metrics": v["val_metrics"],
                "test_metrics": v["test_metrics"],
                "overfit_gap": v["overfit_gap"],
            } for k, v in results.items()
        },
        "best_model": best_name,
        "best_model_path": str(url_dir / "url_classifier.pkl"),
        "existing_model_comparison": {
            "existing_macro_f1": existing_url_f1,
            "existing_per_class": existing_url_per_class,
            "candidate_macro_f1": best["test_metrics"]["macro_f1"],
            "candidate_per_class": best["test_metrics"]["per_class_f1"],
        },
        "warnings": [
            "Class imbalance (5:1) addressed with class_weight='balanced'",
            "Test metrics alone do not imply production readiness",
        ],
    }

    with open(REPORTS_DIR / "PHASE4_STEP5_URL_TRAINING_REPORT.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return results, best_name, report


def main():
    print("=" * 70)
    print("Phase 4 Step 5: Controlled Model Training")
    print("=" * 70)
    print(f"Timestamp: {datetime.now(timezone.utc).isoformat()}")
    print(f"Candidate output: {CANDIDATE_DIR}")
    print(f"Existing models in {MODELS_DIR} will NOT be modified.")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Train text models
    text_results, text_best, text_report = train_text_models()

    # Train URL models
    url_results, url_best, url_report = train_url_models()

    # Save comparison report
    comparison = {
        "phase": "Phase 4 Step 5",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "text": {
            "best_model": text_best,
            "best_path": str(CANDIDATE_DIR / "text" / "text_classifier.pkl"),
            "val_macro_f1": text_results[text_best]["val_metrics"]["macro_f1"],
            "test_macro_f1": text_results[text_best]["test_metrics"]["macro_f1"],
            "test_accuracy": text_results[text_best]["test_metrics"]["accuracy"],
            "per_class_f1": text_results[text_best]["test_metrics"]["per_class_f1"],
            "per_class_recall": text_results[text_best]["test_metrics"]["per_class_recall"],
            "overfit_gap": text_results[text_best]["overfit_gap"],
            "existing_macro_f1": text_report["existing_model_comparison"]["existing_macro_f1"],
            "improvement": text_results[text_best]["test_metrics"]["macro_f1"] - text_report["existing_model_comparison"]["existing_macro_f1"],
        },
        "url": {
            "best_model": url_best,
            "best_path": str(CANDIDATE_DIR / "url" / "url_classifier.pkl"),
            "val_macro_f1": url_results[url_best]["val_metrics"]["macro_f1"],
            "test_macro_f1": url_results[url_best]["test_metrics"]["macro_f1"],
            "test_accuracy": url_results[url_best]["test_metrics"]["accuracy"],
            "per_class_f1": url_results[url_best]["test_metrics"]["per_class_f1"],
            "per_class_recall": url_results[url_best]["test_metrics"]["per_class_recall"],
            "overfit_gap": url_results[url_best]["overfit_gap"],
            "existing_macro_f1": url_report["existing_model_comparison"]["existing_macro_f1"],
            "improvement": url_results[url_best]["test_metrics"]["macro_f1"] - url_report["existing_model_comparison"]["existing_macro_f1"],
        },
        "summary": {
            "text_promote_candidate": text_results[text_best]["test_metrics"]["macro_f1"] >= text_report["existing_model_comparison"]["existing_macro_f1"],
            "url_promote_candidate": url_results[url_best]["test_metrics"]["macro_f1"] >= url_report["existing_model_comparison"]["existing_macro_f1"],
        },
    }

    with open(REPORTS_DIR / "PHASE4_STEP5_MODEL_COMPARISON.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    # Generate markdown reports
    generate_text_markdown(text_results, text_best, text_report)
    generate_url_markdown(url_results, url_best, url_report)
    generate_comparison_markdown(comparison)

    print("\n" + "=" * 70)
    print("STEP 5 COMPLETE")
    print("=" * 70)
    print(f"Text best: {text_best} (test F1={text_results[text_best]['test_metrics']['macro_f1']:.4f})")
    print(f"URL best: {url_best} (test F1={url_results[url_best]['test_metrics']['macro_f1']:.4f})")
    print(f"Candidate models saved to: {CANDIDATE_DIR}")
    print(f"Reports saved to: {REPORTS_DIR}")
    print("\nSTOPPING. Awaiting approval before integration.")


def generate_text_markdown(results, best_name, report):
    best = results[best_name]
    lines = [
        "# Phase 4 Step 5 — Text Model Training Report",
        "",
        f"**Generated:** {report['generated_at']}",
        f"**Dataset:** Remediated text splits (leakage-verified)",
        "",
        "## Dataset",
        f"- Train: {report['dataset']['train_records']} records",
        f"- Val: {report['dataset']['val_records']} records",
        f"- Test: {report['dataset']['test_records']} records",
        f"- Train distribution: {report['dataset']['train_class_distribution']}",
        "",
        "## Preprocessing",
        f"- Vectorizer: TF-IDF (1-2 grams, max 10K features)",
        f"- Vocabulary size: {report['preprocessing']['vocabulary_size']}",
        f"- Fit on: train only",
        "",
        "## Candidate Results",
    ]
    for name, r in results.items():
        lines.append(f"### {name}")
        lines.append(f"- Train time: {r['train_time_seconds']:.2f}s")
        lines.append(f"- Train acc: {r['train_accuracy']:.4f} | Val acc: {r['val_metrics']['accuracy']:.4f} | Gap: {r['overfit_gap']:.4f}")
        lines.append(f"- Val macro-F1: {r['val_metrics']['macro_f1']:.4f}")
        lines.append(f"- Test macro-F1: {r['test_metrics']['macro_f1']:.4f} | Acc: {r['test_metrics']['accuracy']:.4f}")
        lines.append(f"- Per-class F1: {r['test_metrics']['per_class_f1']}")
        lines.append(f"- Per-class recall: {r['test_metrics']['per_class_recall']}")
        lines.append("")
    lines.append(f"## Best Model: {best_name}")
    lines.append(f"- Candidate path: `{report['best_model_path']}`")
    lines.append(f"- Test macro-F1: {best['test_metrics']['macro_f1']:.4f}")
    lines.append(f"- Existing model macro-F1: {report['existing_model_comparison']['existing_macro_f1']:.4f}")
    lines.append("")
    lines.append("## Warnings")
    for w in report["warnings"]:
        lines.append(f"- {w}")
    lines.append("")
    lines.append("## Status: STOPPED — Awaiting approval before integration.")
    with open(REPORTS_DIR / "PHASE4_STEP5_TEXT_TRAINING_REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def generate_url_markdown(results, best_name, report):
    best = results[best_name]
    lines = [
        "# Phase 4 Step 5 — URL Model Training Report",
        "",
        f"**Generated:** {report['generated_at']}",
        f"**Dataset:** Remediated URL splits (domain-leakage-verified)",
        "",
        "## Dataset",
        f"- Train: {report['dataset']['train_records']} records",
        f"- Val: {report['dataset']['val_records']} records",
        f"- Test: {report['dataset']['test_records']} records",
        f"- Train distribution: {report['dataset']['train_class_distribution']}",
        f"- Imbalance: {report['dataset']['imbalance_ratio']}",
        "",
        "## Preprocessing",
        f"- Features: {report['preprocessing']['num_features']} lexical URL features",
        f"- Feature list: {', '.join(report['preprocessing']['features'])}",
        f"- Fit on: train only",
        "",
        "## Candidate Results",
    ]
    for name, r in results.items():
        lines.append(f"### {name}")
        lines.append(f"- Train time: {r['train_time_seconds']:.2f}s")
        lines.append(f"- Train acc: {r['train_accuracy']:.4f} | Val acc: {r['val_metrics']['accuracy']:.4f} | Gap: {r['overfit_gap']:.4f}")
        lines.append(f"- Val macro-F1: {r['val_metrics']['macro_f1']:.4f}")
        lines.append(f"- Test macro-F1: {r['test_metrics']['macro_f1']:.4f} | Acc: {r['test_metrics']['accuracy']:.4f}")
        lines.append(f"- Per-class F1: {r['test_metrics']['per_class_f1']}")
        lines.append(f"- Per-class recall: {r['test_metrics']['per_class_recall']}")
        lines.append("")
    lines.append(f"## Best Model: {best_name}")
    lines.append(f"- Candidate path: `{report['best_model_path']}`")
    lines.append(f"- Test macro-F1: {best['test_metrics']['macro_f1']:.4f}")
    lines.append(f"- Existing model macro-F1: {report['existing_model_comparison']['existing_macro_f1']:.4f}")
    lines.append("")
    lines.append("## Warnings")
    for w in report["warnings"]:
        lines.append(f"- {w}")
    lines.append("")
    lines.append("## Status: STOPPED — Awaiting approval before integration.")
    with open(REPORTS_DIR / "PHASE4_STEP5_URL_TRAINING_REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def generate_comparison_markdown(comparison):
    lines = [
        "# Phase 4 Step 5 — Model Comparison",
        "",
        f"**Generated:** {comparison['generated_at']}",
        "",
        "## Text Models",
        f"- Best: {comparison['text']['best_model']}",
        f"- Val macro-F1: {comparison['text']['val_macro_f1']:.4f}",
        f"- Test macro-F1: {comparison['text']['test_macro_f1']:.4f}",
        f"- Test accuracy: {comparison['text']['test_accuracy']:.4f}",
        f"- Per-class F1: {comparison['text']['per_class_f1']}",
        f"- Per-class recall: {comparison['text']['per_class_recall']}",
        f"- Overfit gap: {comparison['text']['overfit_gap']:.4f}",
        f"- Existing macro-F1: {comparison['text']['existing_macro_f1']:.4f}",
        f"- Improvement: {comparison['text']['improvement']:+.4f}",
        f"- Candidate path: `{comparison['text']['best_path']}`",
        "",
        "## URL Models",
        f"- Best: {comparison['url']['best_model']}",
        f"- Val macro-F1: {comparison['url']['val_macro_f1']:.4f}",
        f"- Test macro-F1: {comparison['url']['test_macro_f1']:.4f}",
        f"- Test accuracy: {comparison['url']['test_accuracy']:.4f}",
        f"- Per-class F1: {comparison['url']['per_class_f1']}",
        f"- Per-class recall: {comparison['url']['per_class_recall']}",
        f"- Overfit gap: {comparison['url']['overfit_gap']:.4f}",
        f"- Existing macro-F1: {comparison['url']['existing_macro_f1']:.4f}",
        f"- Improvement: {comparison['url']['improvement']:+.4f}",
        f"- Candidate path: `{comparison['url']['best_path']}`",
        "",
        "## Summary",
        f"- Text promote candidate: {comparison['summary']['text_promote_candidate']}",
        f"- URL promote candidate: {comparison['summary']['url_promote_candidate']}",
        "",
        "**Status: STOPPED — Awaiting approval before integration.**",
    ]
    with open(REPORTS_DIR / "PHASE4_STEP5_MODEL_COMPARISON.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
