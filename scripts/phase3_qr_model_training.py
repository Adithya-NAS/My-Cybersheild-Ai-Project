#!/usr/bin/env python
"""
Phase 3 QR Model Improvement — Materially Different Training
Target: >90% accuracy, macro-F1, malicious recall on independent test set.
Uses safe CSV datasets only (no pickle deserialization).
"""

import os
import sys
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, precision_score,
    confusion_matrix, classification_report
)
from scipy.sparse import hstack, csr_matrix
import xgboost as xgb

warnings.filterwarnings("ignore")

# ============================================================
# PATHS & CONFIG
# ============================================================
PROJECT_ROOT = Path(r"D:\my-app")
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "phase6_8_training_ready" / "qr"
CANDIDATE_DIR = PROJECT_ROOT / "models" / "candidates" / "phase3" / "qr"
CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = DATA_DIR / "qr_train.csv"
VAL_CSV = DATA_DIR / "qr_val.csv"
TEST_CSV = DATA_DIR / "qr_test.csv"

# Backend contract label mapping
QR_LABEL_MAP = {"benign": 0, "malicious": 1, "tampered": 2}

# TF-IDF Config
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE = (2, 5)
TFIDF_ANALYZER = "char"

# XGBoost Config — regularized for generalization
XGB_PARAMS = {
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "n_estimators": 400,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 2.0,
    "min_child_weight": 3,
    "random_state": 42,
    "n_jobs": -1,
    "tree_method": "hist",
}

THRESHOLD_GRID = np.arange(0.05, 0.95, 0.01)

# Mandatory acceptance targets
TARGET_ACCURACY = 0.90
TARGET_MACRO_F1 = 0.90
TARGET_MALICIOUS_RECALL = 0.90


# ============================================================
# FEATURE ENGINEERING
# ============================================================
def extract_structural_features(payload: str) -> dict:
    """Extract structural features from QR payload text."""
    if not isinstance(payload, str):
        payload = str(payload) if payload is not None else ""

    import re
    feats = {}
    feats["payload_length"] = len(payload)
    feats["num_dots"] = payload.count(".")
    feats["num_slashes"] = payload.count("/")
    feats["num_at"] = payload.count("@")
    feats["num_colons"] = payload.count(":")
    feats["num_semicolons"] = payload.count(";")
    feats["num_equals"] = payload.count("=")
    feats["num_question"] = payload.count("?")
    feats["num_ampersand"] = payload.count("&")
    feats["num_percent"] = payload.count("%")
    feats["num_digits"] = sum(c.isdigit() for c in payload)
    feats["digit_ratio"] = feats["num_digits"] / max(1, len(payload))
    feats["num_upper"] = sum(c.isupper() for c in payload)
    feats["upper_ratio"] = feats["num_upper"] / max(1, len(payload))

    # Entropy
    if len(payload) > 0:
        from collections import Counter
        counts = Counter(payload)
        probs = [c / len(payload) for c in counts.values()]
        feats["entropy"] = -sum(p * np.log2(p) for p in probs)
    else:
        feats["entropy"] = 0.0

    # Suspicious keyword flags
    suspicious_keywords = [
        "phishing", "scam", "fake", "login", "verify", "account", "password",
        "credential", "bank", "paypal", "amazon", "microsoft", "apple", "google",
        "security", "update", "confirm", "validate", "authenticate", "ssn",
        "social", "security", "tax", "refund", "prize", "winner", "claim",
        "urgent", "immediate", "action", "required", "suspended", "locked",
        "expired", "renewal", "license", "dmv", "government", "federal",
        "grant", "award", "invalid", "tampered", "corrupt", "malformed"
    ]
    payload_lower = payload.lower()
    feats["has_suspicious_keyword"] = int(any(kw in payload_lower for kw in suspicious_keywords))
    feats["suspicious_keyword_count"] = sum(1 for kw in suspicious_keywords if kw in payload_lower)

    # URL-specific features
    feats["starts_with_http"] = int(payload_lower.startswith("http://"))
    feats["starts_with_https"] = int(payload_lower.startswith("https://"))
    feats["has_ip_pattern"] = int(bool(re.search(r"\d+\.\d+\.\d+\.\d+", payload)))
    feats["has_port"] = int(":" in payload and not payload_lower.startswith(("http:", "https:", "mailto:", "tel:", "wifi:")))

    # Payload type indicators
    feats["is_url"] = int(payload_lower.startswith(("http://", "https://", "www.")))
    feats["is_email"] = int(payload_lower.startswith("mailto:"))
    feats["is_tel"] = int(payload_lower.startswith("tel:"))
    feats["is_wifi"] = int(payload_lower.startswith("wifi:"))
    feats["is_vcard"] = int(payload_lower.startswith("begin:vcard"))
    feats["is_upi"] = int(payload_lower.startswith("upi:"))

    # Shortener check
    shorteners = ["bit.ly", "tinyurl", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "adf.ly"]
    feats["is_shortened"] = int(any(s in payload_lower for s in shorteners))

    # TLD suspiciousness
    suspicious_tlds = [".xyz", ".top", ".loan", ".click", ".link", ".work", ".party", ".gdn", ".bid", ".stream"]
    feats["has_suspicious_tld"] = int(any(tld in payload_lower for tld in suspicious_tlds))
    common_tlds = [".com", ".org", ".net", ".edu", ".gov", ".io", ".co", ".info", ".biz"]
    feats["has_common_tld"] = int(any(tld in payload_lower for tld in common_tlds))

    return feats


def build_feature_matrix(df: pd.DataFrame, tfidf_vectorizer=None, fit=False):
    """Build combined TF-IDF + structural feature matrix."""
    payloads = df["payload"].fillna("").astype(str).tolist()

    if fit:
        tfidf = TfidfVectorizer(
            analyzer=TFIDF_ANALYZER,
            ngram_range=TFIDF_NGRAM_RANGE,
            max_features=TFIDF_MAX_FEATURES,
            lowercase=False,
            strip_accents=None,
        )
        tfidf.fit(payloads)
    else:
        tfidf = tfidf_vectorizer

    tfidf_features = tfidf.transform(payloads)

    # Structural features
    struct_feats = [extract_structural_features(p) for p in payloads]
    struct_df = pd.DataFrame(struct_feats)
    struct_features = struct_df.values.astype(np.float32)

    # Combine
    combined = hstack([tfidf_features, csr_matrix(struct_features)])

    return combined, tfidf, struct_df.columns.tolist()


# ============================================================
# DATA LOADING
# ============================================================
def load_split(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["label_encoded"] = df["label"].map(QR_LABEL_MAP)
    df = df.dropna(subset=["label_encoded"])
    df["label_encoded"] = df["label_encoded"].astype(int)
    return df


# ============================================================
# TRAINING
# ============================================================
def train_xgboost(X_train, y_train, X_val, y_val):
    """Train XGBoost with early stopping on validation."""
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    evals = [(dtrain, "train"), (dval, "val")]

    model = xgb.train(
        XGB_PARAMS,
        dtrain,
        num_boost_round=XGB_PARAMS["n_estimators"],
        evals=evals,
        early_stopping_rounds=30,
        verbose_eval=50,
    )
    return model


# ============================================================
# THRESHOLD OPTIMIZATION (VALIDATION ONLY)
# ============================================================
def optimize_threshold(model, X_val, y_val):
    """Find threshold that maximizes malicious recall subject to macro-F1 >= 0.90."""
    dval = xgb.DMatrix(X_val)
    val_probs = model.predict(dval)

    malicious_probs = val_probs[:, 1]
    benign_true = (y_val == 0).astype(int)
    malicious_true = (y_val == 1).astype(int)

    best_threshold = 0.5
    best_malicious_recall = 0.0
    best_macro_f1 = 0.0

    for thresh in THRESHOLD_GRID:
        y_pred = val_probs.argmax(axis=1)
        malicious_mask = malicious_probs >= thresh
        y_pred[malicious_mask] = 1

        macro_f1 = f1_score(y_val, y_pred, average="macro")

        benign_pred = (y_pred == 0)
        benign_fpr = 1 - (benign_pred[benign_true == 1].sum() / max(1, benign_true.sum()))

        mal_recall = recall_score(malicious_true, (y_pred == 1).astype(int), zero_division=0)

        if macro_f1 >= TARGET_MACRO_F1 and benign_fpr < 0.15:
            if mal_recall > best_malicious_recall:
                best_malicious_recall = mal_recall
                best_macro_f1 = macro_f1
                best_threshold = thresh

    return best_threshold, best_malicious_recall, best_macro_f1


# ============================================================
# EVALUATION
# ============================================================
def evaluate_model(model, X, y, threshold, split_name):
    """Evaluate with given threshold."""
    dmat = xgb.DMatrix(X)
    probs = model.predict(dmat)
    malicious_probs = probs[:, 1]

    y_pred = probs.argmax(axis=1)
    malicious_mask = malicious_probs >= threshold
    y_pred[malicious_mask] = 1

    acc = accuracy_score(y, y_pred)
    macro_f1 = f1_score(y, y_pred, average="macro")
    mal_recall = recall_score(y == 1, y_pred == 1, zero_division=0)
    mal_precision = precision_score(y == 1, y_pred == 1, zero_division=0)

    report = classification_report(y, y_pred, target_names=["benign", "malicious", "tampered"], output_dict=True, zero_division=0)
    cm = confusion_matrix(y, y_pred)

    benign_true = (y == 0)
    benign_pred = (y_pred == 0)
    benign_fpr = 1 - (benign_pred[benign_true].sum() / max(1, benign_true.sum()))

    return {
        "split": split_name,
        "threshold": threshold,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "malicious_recall": mal_recall,
        "malicious_precision": mal_precision,
        "benign_fpr": benign_fpr,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 70)
    print("PHASE 3 QR MODEL IMPROVEMENT")
    print("=" * 70)
    print(f"Data dir: {DATA_DIR}")
    print(f"Candidate dir: {CANDIDATE_DIR}")

    # Load data
    print("\n[1/6] Loading CSV datasets...")
    train_df = load_split(TRAIN_CSV)
    val_df = load_split(VAL_CSV)
    test_df = load_split(TEST_CSV)

    print(f"  Train: {len(train_df)} samples | Label dist: {train_df['label'].value_counts().to_dict()}")
    print(f"  Val:   {len(val_df)} samples   | Label dist: {val_df['label'].value_counts().to_dict()}")
    print(f"  Test:  {len(test_df)} samples   | Label dist: {test_df['label'].value_counts().to_dict()}")

    # Verify no payload overlap across splits
    train_payloads = set(train_df["payload"].fillna(""))
    val_payloads = set(val_df["payload"].fillna(""))
    test_payloads = set(test_df["payload"].fillna(""))

    train_val_overlap = train_payloads & val_payloads
    train_test_overlap = train_payloads & test_payloads
    val_test_overlap = val_payloads & test_payloads

    print(f"  Train/Val payload overlap: {len(train_val_overlap)}")
    print(f"  Train/Test payload overlap: {len(train_test_overlap)}")
    print(f"  Val/Test payload overlap: {len(val_test_overlap)}")

    if train_test_overlap:
        print("  WARNING: Train/Test payload overlap detected!")

    # Build features
    print("\n[2/6] Building feature matrices...")
    X_train, tfidf, struct_names = build_feature_matrix(train_df, fit=True)
    X_val, _, _ = build_feature_matrix(val_df, tfidf_vectorizer=tfidf, fit=False)
    X_test, _, _ = build_feature_matrix(test_df, tfidf_vectorizer=tfidf, fit=False)

    y_train = train_df["label_encoded"].values
    y_val = val_df["label_encoded"].values
    y_test = test_df["label_encoded"].values

    print(f"  Feature dims: Train {X_train.shape}, Val {X_val.shape}, Test {X_test.shape}")
    print(f"  TF-IDF features: {TFIDF_MAX_FEATURES}, Structural features: {len(struct_names)}")

    # Train
    print("\n[3/6] Training XGBoost (regularized, multiclass)...")
    model = train_xgboost(X_train, y_train, X_val, y_val)
    print(f"  Best iteration: {model.best_iteration}")

    # Threshold optimization (VALIDATION ONLY)
    print("\n[4/6] Optimizing threshold on validation set...")
    best_thresh, val_mal_recall, val_macro_f1 = optimize_threshold(model, X_val, y_val)
    print(f"  Best threshold: {best_thresh:.4f}")
    print(f"  Val malicious recall: {val_mal_recall:.4f}")
    print(f"  Val macro-F1: {val_macro_f1:.4f}")

    # Evaluate on validation
    val_results = evaluate_model(model, X_val, y_val, best_thresh, "validation")

    # Evaluate on TEST (independent)
    print("\n[5/6] Evaluating on independent TEST set...")
    test_results = evaluate_model(model, X_test, y_test, best_thresh, "test")

    print(f"\n  TEST RESULTS:")
    print(f"    Accuracy:         {test_results['accuracy']:.4f}  (target >= {TARGET_ACCURACY})")
    print(f"    Macro-F1:         {test_results['macro_f1']:.4f}  (target >= {TARGET_MACRO_F1})")
    print(f"    Malicious Recall: {test_results['malicious_recall']:.4f}  (target >= {TARGET_MALICIOUS_RECALL})")
    print(f"    Malicious Prec:   {test_results['malicious_precision']:.4f}")
    print(f"    Benign FPR:       {test_results['benign_fpr']:.4f}")
    print(f"    Threshold:        {test_results['threshold']:.4f}")
    print(f"\n  Confusion Matrix (test):")
    cm = np.array(test_results["confusion_matrix"])
    print(f"    {cm}")
    print(f"    Rows: true [benign, malicious, tampered], Cols: pred [benign, malicious, tampered]")

    # Check mandatory targets
    print("\n[6/6] Checking mandatory acceptance targets...")
    targets_met = {
        "accuracy": test_results["accuracy"] >= TARGET_ACCURACY,
        "macro_f1": test_results["macro_f1"] >= TARGET_MACRO_F1,
        "malicious_recall": test_results["malicious_recall"] >= TARGET_MALICIOUS_RECALL,
    }

    for name, met in targets_met.items():
        status = "PASS" if met else "FAIL"
        print(f"  {name}: {status}")

    all_pass = all(targets_met.values())
    print(f"\n  ALL MANDATORY TARGETS MET: {'YES' if all_pass else 'NO'}")

    # Save candidate artifacts
    print("\nSaving candidate artifacts...")

    model_path = CANDIDATE_DIR / "qr_model.xgb"
    model.save_model(str(model_path))

    tfidf_path = CANDIDATE_DIR / "tfidf_vectorizer.pkl"
    with open(tfidf_path, "wb") as f:
        pickle.dump(tfidf, f)

    struct_names_path = CANDIDATE_DIR / "struct_feature_names.pkl"
    with open(struct_names_path, "wb") as f:
        pickle.dump(struct_names, f)

    label_map_path = CANDIDATE_DIR / "label_map.pkl"
    with open(label_map_path, "wb") as f:
        pickle.dump(QR_LABEL_MAP, f)

    threshold_path = CANDIDATE_DIR / "selected_threshold.txt"
    with open(threshold_path, "w") as f:
        f.write(str(best_thresh))

    metadata = {
        "version": "3.0.0",
        "phase": "Phase 3 QR Model Improvement",
        "timestamp": pd.Timestamp.now().isoformat(),
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "train_label_dist": train_df["label"].value_counts().to_dict(),
        "val_label_dist": val_df["label"].value_counts().to_dict(),
        "test_label_dist": test_df["label"].value_counts().to_dict(),
        "tfidf_config": {
            "max_features": TFIDF_MAX_FEATURES,
            "ngram_range": TFIDF_NGRAM_RANGE,
            "analyzer": TFIDF_ANALYZER,
        },
        "xgb_params": XGB_PARAMS,
        "best_iteration": int(model.best_iteration),
        "selected_threshold": float(best_thresh),
        "test_results": {
            "accuracy": float(test_results["accuracy"]),
            "macro_f1": float(test_results["macro_f1"]),
            "malicious_recall": float(test_results["malicious_recall"]),
            "malicious_precision": float(test_results["malicious_precision"]),
            "benign_fpr": float(test_results["benign_fpr"]),
            "confusion_matrix": test_results["confusion_matrix"],
        },
        "val_results": {
            "accuracy": float(val_results["accuracy"]),
            "macro_f1": float(val_results["macro_f1"]),
            "malicious_recall": float(val_results["malicious_recall"]),
            "benign_fpr": float(val_results["benign_fpr"]),
        },
        "targets_met": targets_met,
        "all_targets_met": all_pass,
        "payload_overlap_check": {
            "train_val": int(len(train_val_overlap)),
            "train_test": int(len(train_test_overlap)),
            "val_test": int(len(val_test_overlap)),
        },
        "feature_dims": {
            "tfidf": TFIDF_MAX_FEATURES,
            "structural": len(struct_names),
            "total": int(X_train.shape[1]),
        },
    }

    metadata_path = CANDIDATE_DIR / "training_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  Model:         {model_path}")
    print(f"  TF-IDF:        {tfidf_path}")
    print(f"  Struct names:  {struct_names_path}")
    print(f"  Label map:     {label_map_path}")
    print(f"  Threshold:     {threshold_path}")
    print(f"  Metadata:      {metadata_path}")

    print("\n" + "=" * 70)
    if all_pass:
        print("PHASE 3 QR MODEL: ALL MANDATORY TARGETS MET ON INDEPENDENT TEST SET")
        print("Candidate ready for Phase 6 integration (pending explicit approval).")
    else:
        print("PHASE 3 QR MODEL: TARGETS NOT MET — Further iteration needed.")
    print("=" * 70)

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())