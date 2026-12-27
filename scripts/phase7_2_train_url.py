#!/usr/bin/env python3
"""
Phase 7.2 — URL Model Improvement (candidates only, isolated dir).

Phase 7.1 result: phishing recall 0.9042 PASS (>= 0.85) but macro F1 0.4385
<< 0.80 target. Root cause: model over-predicts phishing — safe recall collapsed
to ~0.19 at threshold 0.24, so ~81% of safe URLs are flagged phishing.

Fixes applied here:
  - Feature engineering: extend 14 lexical features -> 23 features (adds TLD
    risk, digit count, path special chars, query length, suspicious keywords,
    www count, TLD length, double-slash redirect, percent-encoding count).
  - class_weight='balanced' to pull the decision boundary back toward safe
    predictions (improves safe recall and macro F1 while keeping phishing recall
    high).
  - Alternative classifiers: LogisticRegression vs calibrated LinearSVC.
  - Validation-only probability-threshold grid search (0.01-0.99).

Fits on train only, selects model+threshold on validation only, reports test once.
Saves candidate artifacts to models/candidates/phase7_2/url/ — an ISOLATED directory.
Production models under models/ are NEVER touched or replaced here.
Production model replacement requires explicit separate approval (Phase 8).

Backend interface contract (ml_models.py):
- URL: joblib model with predict_proba/classes_, url_feature_names.pkl
       (N lexical features, exact order), label_map.pkl {string:int}.

Targets:
  - phishing recall >= 0.85 on test
  - macro F1 >= 0.80 on test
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
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / "data" / "processed" / "phase6_8_training_ready"
CAND = BASE / "models" / "candidates" / "phase7_2" / "url"
SEED = 42

# Backend label encodings (must match backend / phase 6.4 docs)
URL_LABEL_MAP = {"safe": 0, "phishing": 2}
PHISHING_LABEL = 2
SAFE_LABEL = 0

TARGET_PHISHING_RECALL = 0.85
TARGET_MACRO_F1 = 0.80

# ---------------------------------------------------------------------------
# Feature order (23 features). The first 14 match the Phase 7.1 / backend
# contract; items 15-23 are new Phase 7.2 engineered features.
# ml_models.py must be updated to extract these in the SAME order.
# ---------------------------------------------------------------------------
URL_FEATURE_ORDER = [
    # Phase 7.1 base features (14)
    "url_length", "domain_length", "path_length", "subdomain_count",
    "has_ip", "has_at_symbol", "has_port", "hyphen_count",
    "digit_ratio", "special_char_count", "entropy",
    "path_depth", "has_executable", "is_shortened",
    # Phase 7.2 engineered features (9)
    "tld_is_suspicious", "digit_count", "path_special_char_count",
    "query_length", "has_suspicious_keywords", "www_count", "tld_length",
    "has_double_slash_redirect", "percent_encoding_count",
]

SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "link", "review",
    "country", "kim", "loan", "win", "download", "stream", "racing", "bid",
    "party", "accountant", "date", "download", "faith",
}

SUSPICIOUS_KEYWORDS = {
    "login", "secure", "account", "verify", "update", "signin", "sign-in",
    "bank", "paypal", "webscr", "confirm", "suspended", "locked", "alert",
    "security", "payment", "bonus", "prize", "winner", "claim",
}

T0 = time.time()


def _calc_entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_url_features(url):
    """Extract 23 lexical features from a URL.

    Order must match URL_FEATURE_ORDER exactly (train/inference contract).
    Replicates backend MLModelManager._extract_url_features for the first 14,
    then adds 9 Phase 7.2 engineered features.
    """
    u = str(url)
    parsed = urlparse(u)
    domain = parsed.netloc.lower()
    path = parsed.path
    query = parsed.query

    host_part = domain.split(":")[0]

    # --- base 14 features ---
    url_length = len(u)
    domain_length = len(domain)
    path_length = len(path)
    subdomain_count = len(domain.split(".")) - 2 if domain.count(".") > 1 else 0
    has_ip = bool(re.match(r"^\d+\.\d+\.\d+\.\d+$", host_part))
    has_at_symbol = "@" in u
    has_port = ":" in domain and not domain.startswith("[")
    hyphen_count = domain.count("-")
    digit_ratio = sum(c.isdigit() for c in domain) / max(len(domain), 1)
    special_char_count = sum(1 for c in u if c in r"""!@#$%^&*()_+={}[]|\:;"'<>,?/~`""")
    entropy = _calc_entropy(u)
    path_depth = len([p for p in path.split("/") if p])
    has_executable = any(path.endswith(ext) for ext in [".exe", ".apk", ".zip", ".rar", ".scr"])
    is_shortened = any(s in domain for s in [
        "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "short.ly",
        "is.gd", "buff.ly", "adf.ly", "bc.vc", "tiny.cc",
    ])

    # --- Phase 7.2 engineered features ---
    tld = domain.split(".")[-1] if "." in domain else ""
    tld_is_suspicious = tld.lower() in SUSPICIOUS_TLDS
    digit_count = sum(c.isdigit() for c in u)
    path_special_char_count = sum(1 for c in path if c in r"""!@#$%^&*()_+={}[]|\:;"'<>,?/~`""")
    query_length = len(query)
    u_lower = u.lower()
    has_suspicious_keywords = any(kw in u_lower for kw in SUSPICIOUS_KEYWORDS)
    www_count = u_lower.count("www")
    tld_length = len(tld)
    has_double_slash_redirect = "//" in path
    percent_encoding_count = u.count("%")

    features = {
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
        "tld_is_suspicious": tld_is_suspicious,
        "digit_count": digit_count,
        "path_special_char_count": path_special_char_count,
        "query_length": query_length,
        "has_suspicious_keywords": has_suspicious_keywords,
        "www_count": www_count,
        "tld_length": tld_length,
        "has_double_slash_redirect": has_double_slash_redirect,
        "percent_encoding_count": percent_encoding_count,
    }
    return features


def features_to_vector(features):
    """Replicate backend _features_to_vector exactly (23 features, fixed order)."""
    vector = []
    for f in URL_FEATURE_ORDER:
        val = features.get(f, 0)
        if isinstance(val, bool):
            val = 1.0 if val else 0.0
        vector.append(float(val))
    return vector


def df_xy(df):
    feats = [extract_url_features(u) for u in df["url"].astype(str).tolist()]
    X = np.array([features_to_vector(f) for f in feats])
    y = df["label_encoded"].astype(int).tolist()
    return X, y


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def positive_proba(model, X, pos_label=PHISHING_LABEL):
    """Return P(pos_label) for each sample."""
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    pos_idx = classes.index(pos_label)
    return proba[:, pos_idx], classes


def evaluate_at_threshold(y_true, y_prob, threshold, label_map, name,
                          pos_label=PHISHING_LABEL, neg_label=SAFE_LABEL):
    """Evaluate using a hard decision threshold on P(phishing)."""
    y_true_list = y_true if isinstance(y_true, list) else y_true.tolist()
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = np.where(y_prob_arr >= threshold, pos_label, neg_label).tolist()

    acc = accuracy_score(y_true_list, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_list, y_pred, average="macro", zero_division=0
    )
    w_precision, w_recall, w_f1, _ = precision_recall_fscore_support(
        y_true_list, y_pred, average="weighted", zero_division=0
    )
    labels_present = sorted(set(y_true_list) | set(y_pred))
    cm = confusion_matrix(y_true_list, y_pred, labels=labels_present)
    per_class = {}
    p, r, f, sup = precision_recall_fscore_support(
        y_true_list, y_pred, labels=labels_present, zero_division=0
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
        "threshold": float(threshold),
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
        "n_samples": int(len(y_true_list)),
    }


def search_threshold(model, X_val, y_val, label_map, pos_label=PHISHING_LABEL,
                     neg_label=SAFE_LABEL):
    """Fine-grained threshold search on validation.

    Selection:
      1. Prefer thresholds with macro F1 >= TARGET_MACRO_F1; among them maximize
         phishing recall (tie-break: higher macro F1, then accuracy).
      2. If none meets macro F1 target, choose threshold maximizing macro F1
         subject to phishing recall >= TARGET_PHISHING_RECALL; if still none,
         choose the threshold maximizing (phishing_recall + macro_f1) and
         record target_met=False.
    """
    y_prob, _ = positive_proba(model, X_val, pos_label)
    y_list = y_val if isinstance(y_val, list) else y_val.tolist()

    thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    records = []
    for thr in thresholds:
        m = evaluate_at_threshold(y_list, y_prob, thr, label_map,
                                  f"url_val_thr{thr:.2f}",
                                  pos_label=pos_label, neg_label=neg_label)
        phish_recall = m["per_class"][str(pos_label)]["recall"]
        macro_f1 = m["macro_f1"]
        records.append((thr, phish_recall, macro_f1, m))

    # Candidate 1: meets macro F1 target -> maximize phishing recall
    meets_macro = [r for r in records if r[2] >= TARGET_MACRO_F1]
    if meets_macro:
        best = max(meets_macro,
                   key=lambda r: (r[1], r[2], r[3]["accuracy"]))
        best_thr, best_metrics = best[0], best[3]
        best_metrics["target_phishing_recall_met"] = bool(
            best_metrics["per_class"][str(pos_label)]["recall"] >= TARGET_PHISHING_RECALL)
        best_metrics["target_macro_f1_met"] = True
        best_metrics["selection_rule"] = "max phishing recall s.t. macro F1 >= target"
        return best_thr, best_metrics, records

    # Candidate 2: no threshold meets macro F1 target.
    meets_recall = [r for r in records if r[1] >= TARGET_PHISHING_RECALL]
    if meets_recall:
        best = max(meets_recall, key=lambda r: (r[2], r[1], r[3]["accuracy"]))
        best_thr, best_metrics = best[0], best[3]
        best_metrics["target_phishing_recall_met"] = True
        best_metrics["target_macro_f1_met"] = False
        best_metrics["selection_rule"] = "best macro F1 s.t. phishing recall >= target (macro F1 target NOT met)"
        return best_thr, best_metrics, records

    # Candidate 3: neither target met; maximize combined objective
    best = max(records, key=lambda r: (r[1] + r[2], r[2], r[3]["accuracy"]))
    best_thr, best_metrics = best[0], best[3]
    best_metrics["target_phishing_recall_met"] = bool(
        best_metrics["per_class"][str(pos_label)]["recall"] >= TARGET_PHISHING_RECALL)
    best_metrics["target_macro_f1_met"] = bool(best_metrics["macro_f1"] >= TARGET_MACRO_F1)
    best_metrics["selection_rule"] = "best combined phishing_recall+macro_f1 (targets NOT met)"
    return best_thr, best_metrics, records


def train_url_candidate(class_weight, algo_name, Xtr, ytr, Xva, yva, Xte, yte):
    """Train one candidate, select threshold on validation, evaluate on test."""
    if algo_name == "logistic_regression":
        model = LogisticRegression(
            max_iter=5000, random_state=SEED, class_weight=class_weight,
        )
    else:  # linear_svc_calibrated
        base = LinearSVC(
            random_state=SEED, class_weight=class_weight, max_iter=5000,
        )
        model = CalibratedClassifierCV(base, cv=3)

    model.fit(Xtr, ytr)

    # Threshold selection on validation only
    best_thr, best_val, _ = search_threshold(model, Xva, yva, URL_LABEL_MAP)

    # Train metrics (default threshold 0.5)
    train_prob, _ = positive_proba(model, Xtr)
    train_m = evaluate_at_threshold(ytr, train_prob, 0.5, URL_LABEL_MAP, "url_train")

    # Val metrics at selected threshold
    val_prob, _ = positive_proba(model, Xva)
    val_m = evaluate_at_threshold(yva, val_prob, best_thr, URL_LABEL_MAP, "url_val")

    # Test metrics (reported once, not tuned)
    test_prob, _ = positive_proba(model, Xte)
    test_m = evaluate_at_threshold(yte, test_prob, best_thr, URL_LABEL_MAP, "url_test")

    return {
        "model": model,
        "algo": algo_name,
        "class_weight": class_weight,
        "threshold": best_thr,
        "train": train_m,
        "val": val_m,
        "test": test_m,
    }


def main():
    CAND.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(PREP / "url" / "url_train.csv")
    val = pd.read_csv(PREP / "url" / "url_val.csv")
    test = pd.read_csv(PREP / "url" / "url_test.csv")

    Xtr, ytr = df_xy(train)
    Xva, yva = df_xy(val)
    Xte, yte = df_xy(test)
    print(f"[URL] train={len(Xtr)} val={len(Xva)} test={len(Xte)} classes={Counter(ytr)} "
          f"n_features={Xtr.shape[1]}")

    candidates = []
    for algo in ["logistic_regression", "linear_svc_calibrated"]:
        for cw in [None, "balanced"]:
            name = f"{algo}_cw_{cw}"
            print(f"\n[URL] Training {name} ...")
            res = train_url_candidate(cw, algo, Xtr, ytr, Xva, yva, Xte, yte)
            candidates.append(res)
            print(f"  val_thr={res['threshold']:.2f} "
                  f"val_phishR={res['val']['per_class'][str(PHISHING_LABEL)]['recall']:.4f} "
                  f"val_macroF1={res['val']['macro_f1']:.4f} | "
                  f"test_phishR={res['test']['per_class'][str(PHISHING_LABEL)]['recall']:.4f} "
                  f"test_macroF1={res['test']['macro_f1']:.4f} "
                  f"test_acc={res['test']['accuracy']:.4f}")

    # Selection on validation only: prefer candidates meeting BOTH targets.
    def selection_key(c):
        vm = c["val"]
        phish_r = vm["per_class"][str(PHISHING_LABEL)]["recall"]
        macro_f1 = vm["macro_f1"]
        both_targets = (phish_r >= TARGET_PHISHING_RECALL) and (macro_f1 >= TARGET_MACRO_F1)
        return (both_targets, phish_r, macro_f1, vm["accuracy"])

    candidates.sort(key=selection_key, reverse=True)
    selected = candidates[0]

    print("\n" + "=" * 70)
    print("VALIDATION SELECTION (no test tuning)")
    print("=" * 70)
    header = (f"{'candidate':<42} {'val_thr':<8} {'val_phishR':<11} "
              f"{'val_macroF1':<12} {'test_phishR':<12} {'test_macroF1':<13} {'test_acc':<9}")
    print(header)
    print("-" * len(header))
    for c in candidates:
        vm = c["val"]; tm = c["test"]
        print(f"{c['algo']}_cw_{str(c['class_weight']):<38} {c['threshold']:<8.2f} "
              f"{vm['per_class'][str(PHISHING_LABEL)]['recall']:<11.4f} "
              f"{vm['macro_f1']:<12.4f} "
              f"{tm['per_class'][str(PHISHING_LABEL)]['recall']:<12.4f} "
              f"{tm['macro_f1']:<13.4f} {tm['accuracy']:<9.4f}")

    print(f"\nSELECTED (on val): {selected['algo']} class_weight={selected['class_weight']} "
          f"threshold={selected['threshold']:.2f}")
    print(f"  val phishing recall={selected['val']['per_class'][str(PHISHING_LABEL)]['recall']:.4f}")
    print(f"  val macro F1={selected['val']['macro_f1']:.4f}")

    print("\n" + "=" * 70)
    print("TEST RESULT (reported once, not tuned)")
    print("=" * 70)
    tm = selected["test"]
    phish_r = tm["per_class"][str(PHISHING_LABEL)]["recall"]
    macro_f1 = tm["macro_f1"]
    print(f"model: {selected['algo']} class_weight={selected['class_weight']} "
          f"threshold={selected['threshold']:.2f}")
    print(f"  accuracy={tm['accuracy']:.4f}")
    print(f"  macro_f1={macro_f1:.4f}  weighted_f1={tm['weighted_f1']:.4f}")
    print(f"  phishing recall={phish_r:.4f} (target >= {TARGET_PHISHING_RECALL}) "
          f"{'PASS' if phish_r >= TARGET_PHISHING_RECALL else 'BELOW TARGET'}")
    print(f"  macro F1 >= {TARGET_MACRO_F1}: {'PASS' if macro_f1 >= TARGET_MACRO_F1 else 'BELOW TARGET'}")
    print(f"  per-class test F1: " + ", ".join(
        f"{v['label']}={v['f1']:.4f}" for v in tm["per_class"].values()))
    print(f"  confusion matrix (safe,phishing): {tm['confusion_matrix']}")

    # Save candidate artifacts (isolated dir, production models/ untouched)
    joblib.dump(selected["model"], CAND / "url_classifier.pkl")
    joblib.dump(URL_FEATURE_ORDER, CAND / "url_feature_names.pkl")
    joblib.dump(URL_LABEL_MAP, CAND / "label_map.pkl")
    with open(CAND / "selected_threshold.txt", "w") as f:
        f.write(str(selected["threshold"]))

    metadata = {
        "version": "7.2.0-url-candidate",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "phase6_8_prepared",
        "seed": SEED,
        "split": "70/15/15 stratified, random_state=42",
        "note": "CANDIDATE ONLY — production models/ not modified. Approval required before replacing production models.",
        "target_phishing_recall": TARGET_PHISHING_RECALL,
        "target_macro_f1": TARGET_MACRO_F1,
        "url": {
            "feature_extraction": "23 lexical features (14 base + 9 Phase 7.2 engineered)",
            "feature_order": URL_FEATURE_ORDER,
            "classes": ["safe", "phishing"],
            "label_map": URL_LABEL_MAP,
            "selected_algorithm": selected["algo"],
            "selected_class_weight": selected["class_weight"],
            "selected_threshold": selected["threshold"],
            "threshold_selection": "validation-only fine grid search (0.01-0.99); maximize phishing recall s.t. macro F1 >= target",
            "candidates": [
                {
                    "algorithm": c["algo"],
                    "class_weight": c["class_weight"],
                    "threshold": c["threshold"],
                    "val": {
                        "phishing_recall": c["val"]["per_class"][str(PHISHING_LABEL)]["recall"],
                        "macro_f1": c["val"]["macro_f1"],
                        "accuracy": c["val"]["accuracy"],
                    },
                    "test": {
                        "phishing_recall": c["test"]["per_class"][str(PHISHING_LABEL)]["recall"],
                        "macro_f1": c["test"]["macro_f1"],
                        "accuracy": c["test"]["accuracy"],
                        "per_class": c["test"]["per_class"],
                        "confusion_matrix": c["test"]["confusion_matrix"],
                    },
                }
                for c in candidates
            ],
            "selected_metrics": {
                "train": selected["train"],
                "val": selected["val"],
                "test": selected["test"],
            },
        },
    }
    write_json(metadata, CAND / "training_metadata.json")

    print(f"\nCandidates saved to: {CAND}")
    print(f"Production models/ NOT touched.")
    print(f"Elapsed: {round(time.time()-T0,1)}s")
    print("STOPPED — awaiting explicit approval before replacing production models/.")


if __name__ == "__main__":
    main()
