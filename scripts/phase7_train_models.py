#!/usr/bin/env python3
"""
Phase 7 — Model Training (candidates only).

Trains text + URL classifiers on the Phase 6.8 prepared splits and saves
candidate artifacts to models/candidates/phase7/ — an ISOLATED directory.
Production models under models/ are NEVER touched or replaced here.
Production model replacement requires explicit separate approval.

Backend interface contract (ml_models.py):
- Text:  joblib model with predict_proba/classes_, text_vectorizer.pkl (transform),
          label_map.pkl {string:int}. Preprocess = lower().strip().
- URL:   joblib model with predict_proba/classes_, url_feature_names.pkl
          (14 lexical features, exact order), label_map.pkl {string:int}.
"""

import os
import re
import json
import math
import time
import hashlib
from pathlib import Path
from collections import Counter
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
)

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / "data" / "processed" / "phase6_8_training_ready"
CAND = BASE / "models" / "candidates" / "phase7"
SEED = 42

# Backend label encodings (must match backend / phase 6.4 docs)
TEXT_LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}
URL_LABEL_MAP = {"safe": 0, "phishing": 2}

# URL feature order MUST match backend _features_to_vector / url_feature_names.pkl
URL_FEATURE_ORDER = [
    "url_length", "domain_length", "path_length", "subdomain_count",
    "has_ip", "has_at_symbol", "has_port", "hyphen_count",
    "digit_ratio", "special_char_count", "entropy",
    "path_depth", "has_executable", "is_shortened",
]

T0 = time.time()


def norm_text(s):
    if s is None:
        return ""
    s = str(s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _calc_entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_url_features(url):
    """Replicate backend MLModelManager._extract_url_features exactly."""
    parsed = urlparse(str(url))
    domain = parsed.netloc.lower()
    path = parsed.path
    features = {
        "url_length": len(str(url)),
        "domain_length": len(domain),
        "path_length": len(path),
        "subdomain_count": len(domain.split(".")) - 2 if domain.count(".") > 1 else 0,
        "has_ip": bool(re.match(r"^\d+\.\d+\.\d+\.\d+$", domain.split(":")[0])),
        "has_at_symbol": "@" in str(url),
        "has_port": ":" in domain and not domain.startswith("["),
        "hyphen_count": domain.count("-"),
        "digit_ratio": sum(c.isdigit() for c in domain) / max(len(domain), 1),
        "special_char_count": sum(1 for c in str(url) if c in r"""!@#$%^&*()_+={}[]|\:;"'<>,?/~`"""),
        "entropy": _calc_entropy(str(url)),
        "path_depth": len([p for p in path.split("/") if p]),
        "has_executable": any(path.endswith(ext) for ext in [".exe", ".apk", ".zip", ".rar", ".scr"]),
        "is_shortened": any(s in domain for s in [
            "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "short.ly",
            "is.gd", "buff.ly", "adf.ly", "bc.vc", "tiny.cc",
        ]),
    }
    return features


def features_to_vector(features):
    """Replicate backend _features_to_vector exactly (14 features, fixed order)."""
    vector = []
    for f in URL_FEATURE_ORDER:
        val = features.get(f, 0)
        if isinstance(val, bool):
            val = 1.0 if val else 0.0
        vector.append(float(val))
    return vector


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def evaluate_clf(model, X, y, label_map, name):
    """Return metrics dict. Works for models whose classes_ ⊆ label_map values."""
    y_pred = model.predict(X)
    y_list = y if isinstance(y, list) else y.tolist()
    pred_list = y_pred.tolist() if hasattr(y_pred, "tolist") else list(y_pred)
    acc = accuracy_score(y_list, pred_list)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_list, pred_list, average="macro", zero_division=0
    )
    w_precision, w_recall, w_f1, _ = precision_recall_fscore_support(
        y_list, pred_list, average="weighted", zero_division=0
    )
    labels_present = sorted(set(y_list) | set(pred_list))
    cm = confusion_matrix(y_list, pred_list, labels=labels_present)
    per_class = {}
    p, r, f, sup = precision_recall_fscore_support(
        y_list, pred_list, labels=labels_present, zero_division=0
    )
    inv_map = {v: k for k, v in label_map.items()}
    for i, lbl in enumerate(labels_present):
        per_class[str(lbl)] = {
            "label": inv_map.get(int(lbl), str(lbl)),
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(sup[i]),
        }
    return {
        "model": name,
        "accuracy": float(acc),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "weighted_precision": float(w_precision),
        "weighted_recall": float(w_recall),
        "weighted_f1": float(w_f1),
        "labels": [inv_map.get(int(l), str(l)) for l in labels_present],
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "n_samples": int(len(y)),
    }


def train_text():
    print("\n[TEXT] Training text classifier ...")
    train = pd.read_csv(PREP / "text" / "train" / "text_train.csv")
    val = pd.read_csv(PREP / "text" / "val" / "text_val.csv")
    test = pd.read_csv(PREP / "text" / "test" / "text_test.csv")

    X_train = train["norm_text"].astype(str).map(norm_text).tolist()
    y_train = train["label_encoded"].astype(int).tolist()
    X_val = val["norm_text"].astype(str).map(norm_text).tolist()
    y_val = val["label_encoded"].astype(int).tolist()
    X_test = test["norm_text"].astype(str).map(norm_text).tolist()
    y_test = test["label_encoded"].astype(int).tolist()

    print(f"[TEXT] train={len(X_train)} val={len(X_val)} test={len(X_test)} "
          f"classes={Counter(y_train)}")

    vectorizer = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), max_features=5000, lowercase=False,
    )
    Xtr = vectorizer.fit_transform(X_train)
    Xva = vectorizer.transform(X_val)
    Xte = vectorizer.transform(X_test)
    print(f"[TEXT] TF-IDF features={Xtr.shape[1]}")

    model = LogisticRegression(
        max_iter=2000, random_state=SEED, n_jobs=1,
    )
    model.fit(Xtr, y_train)

    train_m = evaluate_clf(model, Xtr, y_train, TEXT_LABEL_MAP, "text_train")
    val_m = evaluate_clf(model, Xva, y_val, TEXT_LABEL_MAP, "text_val")
    test_m = evaluate_clf(model, Xte, y_test, TEXT_LABEL_MAP, "text_test")

    print(f"[TEXT] train_acc={train_m['accuracy']:.4f} val_acc={val_m['accuracy']:.4f} "
          f"test_acc={test_m['accuracy']:.4f}")
    print(f"[TEXT] test macro_f1={test_m['macro_f1']:.4f} weighted_f1={test_m['weighted_f1']:.4f}")

    return {
        "model": model, "vectorizer": vectorizer,
        "train": train_m, "val": val_m, "test": test_m,
    }


def train_url():
    print("\n[URL] Training URL classifier ...")
    train = pd.read_csv(PREP / "url" / "url_train.csv")
    val = pd.read_csv(PREP / "url" / "url_val.csv")
    test = pd.read_csv(PREP / "url" / "url_test.csv")

    def df_xy(df):
        feats = [extract_url_features(u) for u in df["url"].astype(str).tolist()]
        X = np.array([features_to_vector(f) for f in feats])
        y = df["label_encoded"].astype(int).tolist()
        return X, y

    Xtr, ytr = df_xy(train)
    Xva, yva = df_xy(val)
    Xte, yte = df_xy(test)
    print(f"[URL] train={len(Xtr)} val={len(Xva)} test={len(Xte)} classes={Counter(ytr)} "
          f"n_features={Xtr.shape[1]}")

    model = LogisticRegression(
        max_iter=2000, random_state=SEED, n_jobs=1,
    )
    model.fit(Xtr, ytr)

    train_m = evaluate_clf(model, Xtr, ytr, URL_LABEL_MAP, "url_train")
    val_m = evaluate_clf(model, Xva, yva, URL_LABEL_MAP, "url_val")
    test_m = evaluate_clf(model, Xte, yte, URL_LABEL_MAP, "url_test")

    print(f"[URL] train_acc={train_m['accuracy']:.4f} val_acc={val_m['accuracy']:.4f} "
          f"test_acc={test_m['accuracy']:.4f}")
    print(f"[URL] test macro_f1={test_m['macro_f1']:.4f} weighted_f1={test_m['weighted_f1']:.4f}")

    return {
        "model": model,
        "train": train_m, "val": val_m, "test": test_m,
    }


def main():
    CAND.mkdir(parents=True, exist_ok=True)

    text_res = train_text()
    url_res = train_url()

    # Save candidate artifacts (isolated dir, production models/ untouched)
    joblib.dump(text_res["model"], CAND / "text_classifier.pkl")
    joblib.dump(text_res["vectorizer"], CAND / "text_vectorizer.pkl")
    joblib.dump(URL_LABEL_MAP if False else TEXT_LABEL_MAP, CAND / "label_map.pkl")
    joblib.dump(url_res["model"], CAND / "url_classifier.pkl")
    joblib.dump(URL_FEATURE_ORDER, CAND / "url_feature_names.pkl")

    metadata = {
        "version": "7.0.0-candidate",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "phase6_8_prepared",
        "seed": SEED,
        "split": "70/15/15 stratified, random_state=42",
        "note": "CANDIDATE ONLY — production models/ not modified. Approval required before replacing production models.",
        "text": {
            "algorithm": "LogisticRegression",
            "feature_extraction": "TF-IDF (word, 1-2 grams, max_features=5000)",
            "classes": ["safe", "spam", "phishing", "scam"],
            "label_map": TEXT_LABEL_MAP,
            "metrics": {"train": text_res["train"], "val": text_res["val"], "test": text_res["test"]},
            "selected_model": "LogisticRegression",
        },
        "url": {
            "algorithm": "LogisticRegression",
            "feature_extraction": "14 lexical features",
            "feature_order": URL_FEATURE_ORDER,
            "classes": ["safe", "phishing"],
            "label_map": URL_LABEL_MAP,
            "metrics": {"train": url_res["train"], "val": url_res["val"], "test": url_res["test"]},
            "selected_model": "LogisticRegression",
        },
        "label_map": TEXT_LABEL_MAP,
    }
    write_json(metadata, CAND / "training_metadata.json")

    # Console summary
    print("\n" + "=" * 60)
    print("PHASE 7 — TRAINING COMPLETE (candidates only)")
    print("=" * 60)
    print(f"Text  test accuracy={text_res['test']['accuracy']:.4f} "
          f"macro_f1={text_res['test']['macro_f1']:.4f}")
    print(f"URL   test accuracy={url_res['test']['accuracy']:.4f} "
          f"macro_f1={url_res['test']['macro_f1']:.4f}")
    print(f"Candidates saved to: {CAND}")
    print(f"Production models/ NOT touched.")
    print(f"Elapsed: {round(time.time()-T0,1)}s")
    print("=" * 60)
    print("STOPPED — awaiting explicit approval before replacing production models/.")


if __name__ == "__main__":
    main()
