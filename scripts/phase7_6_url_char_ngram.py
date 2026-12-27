#!/usr/bin/env python3
"""
Phase 7.6 — URL Model Improvement with Character N-Gram + Structural Features.

Phase 7.5 (lexical-only XGBoost, 23 features) reached macro-F1 ~0.8236 and
phishing recall ~0.9385 on test but FAILED the new >90% target and produced
benign false positives (e.g. https://www.google.com classified as phishing).
Root cause: purely structural/lexical features cannot reliably distinguish
benign domains (google.com) from phishing URLs that mimic them.

Fixes applied here (materially different from phase7_5):
  - Character 3-gram and 4-gram frequency vectors learned from TRAINING URLs
    only (no leakage), combined with structural/lexical features. Character
    n-grams capture the lexical signatures of benign domains (e.g. "goo",
    "ogo", "gle", "ogle") vs phishing URLs, addressing safe-URL false
    positives WITHOUT hardcoding any safe domain list.
  - NO domain_lookup domain features (which caused google.com false positives
    when a domain was absent from the lookup table).
  - XGBoost with scale_pos_weight tuned on validation.
  - Validation-only threshold selection: maximize phishing recall s.t.
    macro-F1 >= 0.90 (and benign FPR < 0.10).
  - Report test once, never tuned on test.

Targets (mandatory, all must PASS on test):
  - accuracy > 0.90
  - macro F1 > 0.90
  - phishing recall > 0.90
  - benign false-positive rate < 0.10

Saves candidate artifacts to models/candidates/phase7_6/url/ — ISOLATED dir.
Production models under models/ are NEVER touched or replaced here.
Production model replacement requires explicit separate approval (Phase 8).

Backend interface contract (ml_models.py):
- URL: joblib model with predict_proba/classes_, url_feature_names.pkl
       (exact feature order), label_map.pkl {string:int}, selected_threshold.txt.
"""

import sys
import time
import re
import math
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import joblib
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / "data" / "processed" / "phase6_8_training_ready"
CAND = BASE / "models" / "candidates" / "phase7_6" / "url"
SEED = 42

# Backend label encodings (must match backend / phase 6.4 docs)
URL_LABEL_MAP = {"safe": 0, "phishing": 2}
PHISHING_LABEL = 2
SAFE_LABEL = 0

# Internal binary labels for XGBoost (requires classes [0, 1]):
#   safe=0, phishing=1  (mapped to/from URL_LABEL_MAP at the contract boundary)
INTERNAL_LABEL_MAP = {"safe": 0, "phishing": 1}
INTERNAL_PHISHING_LABEL = 1
INTERNAL_SAFE_LABEL = 0

# Mandatory acceptance targets (>90%, not 80%)
TARGET_ACCURACY = 0.90
TARGET_MACRO_F1 = 0.90
TARGET_PHISHING_RECALL = 0.90
TARGET_BENIGN_FPR = 0.10  # false-positive rate on safe (benign) URLs must be < 10%

# ---------------------------------------------------------------------------
# Structural (lexical) feature order — 23 features, mirrors phase7_2.
# These are combined with character n-gram features (appended after).
# ---------------------------------------------------------------------------
STRUCTURAL_FEATURE_ORDER = [
    "url_length", "domain_length", "path_length", "subdomain_count",
    "has_ip", "has_at_symbol", "has_port", "hyphen_count",
    "digit_ratio", "special_char_count", "entropy",
    "path_depth", "has_executable", "is_shortened",
    "tld_is_suspicious", "digit_count", "path_special_char_count",
    "query_length", "has_suspicious_keywords", "www_count", "tld_length",
    "has_double_slash_redirect", "percent_encoding_count",
]

SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "link", "review",
    "country", "kim", "loan", "win", "download", "stream", "racing", "bid",
    "party", "accountant", "date", "faith",
}

SUSPICIOUS_KEYWORDS = {
    "login", "secure", "account", "verify", "update", "signin", "sign-in",
    "bank", "paypal", "webscr", "confirm", "suspended", "locked", "alert",
    "security", "payment", "bonus", "prize", "winner", "claim",
}

SHORTENED_DOMAINS = [
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "short.ly",
    "is.gd", "buff.ly", "adf.ly", "bc.vc", "tiny.cc",
]

EXECUTABLE_EXTS = [".exe", ".apk", ".zip", ".rar", ".scr"]
SPECIAL_CHARS = set(r"""!@#$%^&*()_+={}[]|\:;"'<>,?/~`""")

# Character n-gram configuration
CHAR_NGRAM_RANGE = (3, 4)
MAX_NGRAM_FEATURES = 500  # top n-grams by frequency in training URLs only

T0 = time.time()


def _calc_entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_structural_features(url):
    """Extract 23 structural/lexical features from a URL.

    Order must match STRUCTURAL_FEATURE_ORDER exactly.
    Replicates backend MLModelManager._extract_url_features lexical portion.
    """
    u = str(url)
    m = re.match(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*)://([^/?#]+)(.*)$", u)
    if m:
        domain = m.group(1).lower()
        rest = m.group(2)
    else:
        parts = u.split("/", 1)
        domain = parts[0].lower()
        rest = u[len(domain):]

    path = rest.split("?", 1)[0]
    query = rest.split("?", 1)[1] if "?" in rest else ""
    host_part = domain.split(":")[0]

    url_length = len(u)
    domain_length = len(domain)
    path_length = len(path)
    subdomain_count = len(domain.split(".")) - 2 if domain.count(".") > 1 else 0
    has_ip = bool(re.match(r"^\d+\.\d+\.\d+\.\d+$", host_part))
    has_at_symbol = "@" in u
    has_port = ":" in domain and not domain.startswith("[")
    hyphen_count = domain.count("-")
    digit_ratio = sum(c.isdigit() for c in domain) / max(len(domain), 1)
    special_char_count = sum(1 for c in u if c in SPECIAL_CHARS)
    entropy = _calc_entropy(u)
    path_depth = len([p for p in path.split("/") if p])
    has_executable = any(path.endswith(ext) for ext in EXECUTABLE_EXTS)
    is_shortened = any(s in domain for s in SHORTENED_DOMAINS)

    tld = domain.split(".")[-1] if "." in domain else ""
    tld_is_suspicious = tld.lower() in SUSPICIOUS_TLDS
    digit_count = sum(c.isdigit() for c in u)
    path_special_char_count = sum(1 for c in path if c in SPECIAL_CHARS)
    query_length = len(query)
    u_lower = u.lower()
    has_suspicious_keywords = any(kw in u_lower for kw in SUSPICIOUS_KEYWORDS)
    www_count = u_lower.count("www")
    tld_length = len(tld)
    has_double_slash_redirect = "//" in path
    percent_encoding_count = u.count("%")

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


def structural_to_vector(features):
    vector = []
    for f in STRUCTURAL_FEATURE_ORDER:
        val = features.get(f, 0)
        if isinstance(val, bool):
            val = 1.0 if val else 0.0
        vector.append(float(val))
    return vector


def build_structural_matrix(urls):
    feats = [extract_structural_features(u) for u in urls]
    return np.array([structural_to_vector(f) for f in feats], dtype=float)


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def positive_proba(model, X, pos_label=INTERNAL_PHISHING_LABEL):
    """Return P(pos_label) for each sample.

    pos_label refers to the INTERNAL binary label (0=safe, 1=phishing) used to
    train XGBoost, since model.classes_ == [0, 1]. Predictions are mapped back
    to the original backend labels (0=safe, 2=phishing) in evaluate_at_threshold.
    """
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    pos_idx = classes.index(pos_label)
    return proba[:, pos_idx], classes


def evaluate_at_threshold(y_true, y_prob, threshold, label_map, name,
                          pos_label=INTERNAL_PHISHING_LABEL, neg_label=INTERNAL_SAFE_LABEL):
    """Evaluate using a hard decision threshold on P(phishing).

    y_true and y_pred are expected in INTERNAL binary labels (0=safe, 1=phishing).
    label_map is the backend contract map ({safe:0, phishing:2}) used only for
    display names in per-class metrics.

    Also computes benign false-positive rate = FP / (FP + TN) on safe URLs.
    """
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
    # Build display names: prefer backend label_map, fall back to internal names.
    inv_backend = {v: k for k, v in label_map.items()}
    internal_name = {INTERNAL_SAFE_LABEL: "safe", INTERNAL_PHISHING_LABEL: "phishing"}
    for i, lbl in enumerate(labels_present):
        per_class[str(lbl)] = {
            "label": inv_backend.get(int(lbl), internal_name.get(int(lbl), str(lbl))),
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(sup[i]),
        }

    # Benign false-positive rate: safe URLs predicted as phishing / all safe URLs
    # labels_present order is [safe(0), phishing(2)] typically.
    benign_fpr = 0.0
    if len(labels_present) == 2:
        # cm[i][j]: true=labels_present[i], pred=labels_present[j]
        safe_idx = labels_present.index(neg_label) if neg_label in labels_present else None
        phish_idx = labels_present.index(pos_label) if pos_label in labels_present else None
        if safe_idx is not None:
            total_safe = cm[safe_idx].sum()
            if total_safe > 0 and phish_idx is not None:
                fp = cm[safe_idx][phish_idx]
                benign_fpr = float(fp) / float(total_safe)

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
        "benign_fpr": benign_fpr,
        "labels": [inv_backend.get(int(l), internal_name.get(int(l), str(l))) for l in labels_present],
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "n_samples": int(len(y_true_list)),
    }


def search_threshold(model, X_val, y_val, label_map, pos_label=INTERNAL_PHISHING_LABEL,
                     neg_label=INTERNAL_SAFE_LABEL):
    """Fine-grained threshold search on validation only.

    Selection rule:
      1. Among thresholds with macro F1 >= TARGET_MACRO_F1 AND benign FPR
         < TARGET_BENIGN_FPR, maximize phishing recall (tie-break: higher
         macro F1, then accuracy).
      2. If none meets both, prefer thresholds with macro F1 >= target and
         maximize phishing recall among them (record fpr_target_met=False).
      3. If still none, maximize (phishing_recall + macro_f1) and record
         target_met=False.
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
        benign_fpr = m["benign_fpr"]
        records.append((thr, phish_recall, macro_f1, benign_fpr, m))

    # Candidate 1: meets macro F1 target AND benign FPR target -> maximize phishing recall
    meets_both = [r for r in records if r[2] >= TARGET_MACRO_F1 and r[3] < TARGET_BENIGN_FPR]
    if meets_both:
        best = max(meets_both, key=lambda r: (r[1], r[2], r[4]["accuracy"]))
        best_thr, best_metrics = best[0], best[4]
        best_metrics["target_phishing_recall_met"] = bool(
            best_metrics["per_class"][str(pos_label)]["recall"] >= TARGET_PHISHING_RECALL)
        best_metrics["target_macro_f1_met"] = True
        best_metrics["target_benign_fpr_met"] = True
        best_metrics["target_accuracy_met"] = bool(best_metrics["accuracy"] >= TARGET_ACCURACY)
        best_metrics["selection_rule"] = ("max phishing recall s.t. macro F1 >= 0.90 "
                                          "and benign FPR < 0.10")
        return best_thr, best_metrics, records

    # Candidate 2: macro F1 target met but benign FPR not -> still maximize phishR s.t. macro F1
    meets_macro = [r for r in records if r[2] >= TARGET_MACRO_F1]
    if meets_macro:
        best = max(meets_macro, key=lambda r: (r[1], r[2], r[4]["accuracy"]))
        best_thr, best_metrics = best[0], best[4]
        best_metrics["target_phishing_recall_met"] = bool(
            best_metrics["per_class"][str(pos_label)]["recall"] >= TARGET_PHISHING_RECALL)
        best_metrics["target_macro_f1_met"] = True
        best_metrics["target_benign_fpr_met"] = False
        best_metrics["target_accuracy_met"] = bool(best_metrics["accuracy"] >= TARGET_ACCURACY)
        best_metrics["selection_rule"] = ("max phishing recall s.t. macro F1 >= 0.90 "
                                          "(benign FPR target NOT met on val)")
        return best_thr, best_metrics, records

    # Candidate 3: neither target met; maximize combined objective
    best = max(records, key=lambda r: (r[1] + r[2], r[2], r[4]["accuracy"]))
    best_thr, best_metrics = best[0], best[4]
    best_metrics["target_phishing_recall_met"] = bool(
        best_metrics["per_class"][str(pos_label)]["recall"] >= TARGET_PHISHING_RECALL)
    best_metrics["target_macro_f1_met"] = bool(best_metrics["macro_f1"] >= TARGET_MACRO_F1)
    best_metrics["target_benign_fpr_met"] = bool(best_metrics["benign_fpr"] < TARGET_BENIGN_FPR)
    best_metrics["target_accuracy_met"] = bool(best_metrics["accuracy"] >= TARGET_ACCURACY)
    best_metrics["selection_rule"] = ("best combined phishing_recall+macro_f1 (targets NOT met)")
    return best_thr, best_metrics, records


def train_url_candidate(scale_pos_weight, Xtr, ytr, Xva, yva, Xte, yte):
    """Train one XGBoost candidate, select threshold on validation, evaluate on test."""
    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=SEED,
        n_jobs=2,
        tree_method="hist",
        eval_metric="logloss",
        use_label_encoder=False,
    )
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
        "scale_pos_weight": scale_pos_weight,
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

    print(f"[URL] train={len(train)} val={len(val)} test={len(test)} "
          f"classes={Counter(train['label_encoded'].astype(int).tolist())} (backend)")

    # ---- Structural features (fit-free, deterministic) ----
    print("[URL] Extracting structural features ...")
    Xtr_struct = build_structural_matrix(train["url"].astype(str).tolist())
    Xva_struct = build_structural_matrix(val["url"].astype(str).tolist())
    Xte_struct = build_structural_matrix(test["url"].astype(str).tolist())
    print(f"      structural dim={Xtr_struct.shape[1]}")

    # ---- Character n-gram features (fit on TRAIN only — no leakage) ----
    print(f"[URL] Fitting character {CHAR_NGRAM_RANGE}-gram vectorizer on TRAIN URLs only ...")
    char_vectorizer = CountVectorizer(
        analyzer="char",
        ngram_range=CHAR_NGRAM_RANGE,
        max_features=MAX_NGRAM_FEATURES,
        dtype=np.float32,
    )
    char_vectorizer.fit(train["url"].astype(str).tolist())
    ngram_feature_names = char_vectorizer.get_feature_names_out()
    print(f"      n-gram vocab size={len(ngram_feature_names)}")

    Xtr_ngram = char_vectorizer.transform(train["url"].astype(str).tolist())
    Xva_ngram = char_vectorizer.transform(val["url"].astype(str).tolist())
    Xte_ngram = char_vectorizer.transform(test["url"].astype(str).tolist())

    # ---- Combine: [structural (dense) | n-gram (sparse)] ----
    Xtr = hstack([csr_matrix(Xtr_struct), Xtr_ngram]).tocsr()
    Xva = hstack([csr_matrix(Xva_struct), Xva_ngram]).tocsr()
    Xte = hstack([csr_matrix(Xte_struct), Xte_ngram]).tocsr()

    ytr = [INTERNAL_LABEL_MAP[l] for l in train["label"].astype(str).tolist()]
    yva = [INTERNAL_LABEL_MAP[l] for l in val["label"].astype(str).tolist()]
    yte = [INTERNAL_LABEL_MAP[l] for l in test["label"].astype(str).tolist()]
    print(f"      internal classes={Counter(ytr)}")

    print(f"[URL] combined Xtr shape={Xtr.shape}  n_features={Xtr.shape[1]} "
          f"(structural={Xtr_struct.shape[1]} + ngram={len(ngram_feature_names)})")

    # Full feature order for the contract file: structural first, then n-grams
    URL_FEATURE_ORDER = STRUCTURAL_FEATURE_ORDER + [f"char_ngram:{g}" for g in ngram_feature_names]

    # ---- Train candidates with different scale_pos_weight ----
    candidates = []
    for spw in [1, 3, 5, 10]:
        name = f"xgboost_charngram_spw{spw}"
        print(f"\n[URL] Training {name} ...")
        res = train_url_candidate(spw, Xtr, ytr, Xva, yva, Xte, yte)
        candidates.append(res)
        tm = res["test"]
        phish_r = tm["per_class"][str(INTERNAL_PHISHING_LABEL)]["recall"]
        macro_f1 = tm["macro_f1"]
        print(f"  val_thr={res['threshold']:.2f} "
              f"val_phishR={res['val']['per_class'][str(INTERNAL_PHISHING_LABEL)]['recall']:.4f} "
              f"val_macroF1={res['val']['macro_f1']:.4f} "
              f"val_benignFPR={res['val']['benign_fpr']:.4f} | "
              f"test_phishR={phish_r:.4f} test_macroF1={macro_f1:.4f} "
              f"test_acc={tm['accuracy']:.4f} test_benignFPR={tm['benign_fpr']:.4f}")

    # Selection on validation only:
    # Prefer candidates meeting ALL targets on validation (macroF1>=0.90, benignFPR<0.10).
    def selection_key(c):
        vm = c["val"]
        phish_r = vm["per_class"][str(INTERNAL_PHISHING_LABEL)]["recall"]
        macro_f1 = vm["macro_f1"]
        benign_fpr = vm["benign_fpr"]
        acc = vm["accuracy"]
        all_targets = (phish_r >= TARGET_PHISHING_RECALL and
                       macro_f1 >= TARGET_MACRO_F1 and
                       benign_fpr < TARGET_BENIGN_FPR and
                       acc >= TARGET_ACCURACY)
        return (all_targets, phish_r, macro_f1, -benign_fpr, acc)

    candidates.sort(key=selection_key, reverse=True)
    selected = candidates[0]

    print("\n" + "=" * 70)
    print("VALIDATION SELECTION (no test tuning)")
    print("=" * 70)
    header = (f"{'candidate':<36} {'val_thr':<8} {'val_phishR':<11} "
              f"{'val_macroF1':<12} {'val_benignFPR':<13} "
              f"{'test_phishR':<12} {'test_macroF1':<13} {'test_acc':<9} {'test_fpr':<9}")
    print(header)
    print("-" * len(header))
    for c in candidates:
        vm = c["val"]; tm = c["test"]
        print(f"xgboost_charngram_spw{str(c['scale_pos_weight']):<32} {c['threshold']:<8.2f} "
              f"{vm['per_class'][str(INTERNAL_PHISHING_LABEL)]['recall']:<11.4f} "
              f"{vm['macro_f1']:<12.4f} {vm['benign_fpr']:<13.4f} "
              f"{tm['per_class'][str(INTERNAL_PHISHING_LABEL)]['recall']:<12.4f} "
              f"{tm['macro_f1']:<13.4f} {tm['accuracy']:<9.4f} {tm['benign_fpr']:<9.4f}")

    print(f"\nSELECTED (on val): scale_pos_weight={selected['scale_pos_weight']} "
          f"threshold={selected['threshold']:.2f}")
    print(f"  val phishing recall={selected['val']['per_class'][str(INTERNAL_PHISHING_LABEL)]['recall']:.4f}")
    print(f"  val macro F1={selected['val']['macro_f1']:.4f}")
    print(f"  val benign FPR={selected['val']['benign_fpr']:.4f}")

    print("\n" + "=" * 70)
    print("TEST RESULT (reported once, not tuned)")
    print("=" * 70)
    tm = selected["test"]
    phish_r = tm["per_class"][str(INTERNAL_PHISHING_LABEL)]["recall"]
    macro_f1 = tm["macro_f1"]
    acc = tm["accuracy"]
    benign_fpr = tm["benign_fpr"]
    print(f"model: xgboost_charngram_spw{selected['scale_pos_weight']} "
          f"threshold={selected['threshold']:.2f}")
    print(f"  accuracy={acc:.4f} (target > {TARGET_ACCURACY}) "
          f"{'PASS' if acc > TARGET_ACCURACY else 'BELOW TARGET'}")
    print(f"  macro_f1={macro_f1:.4f} (target > {TARGET_MACRO_F1}) "
          f"{'PASS' if macro_f1 > TARGET_MACRO_F1 else 'BELOW TARGET'}")
    print(f"  phishing recall={phish_r:.4f} (target > {TARGET_PHISHING_RECALL}) "
          f"{'PASS' if phish_r > TARGET_PHISHING_RECALL else 'BELOW TARGET'}")
    print(f"  benign_fpr={benign_fpr:.4f} (target < {TARGET_BENIGN_FPR}) "
          f"{'PASS' if benign_fpr < TARGET_BENIGN_FPR else 'BELOW TARGET'}")
    print(f"  weighted_f1={tm['weighted_f1']:.4f}")
    print(f"  per-class test F1: " + ", ".join(
        f"{v['label']}={v['f1']:.4f}" for v in tm["per_class"].values()))
    print(f"  confusion matrix (safe,phishing): {tm['confusion_matrix']}")

    all_pass = (acc > TARGET_ACCURACY and macro_f1 > TARGET_MACRO_F1 and
                phish_r > TARGET_PHISHING_RECALL and benign_fpr < TARGET_BENIGN_FPR)
    print(f"\nALL MANDATORY TARGETS PASS ON TEST: {all_pass}")

    # ---- Save candidate artifacts (isolated dir, production models/ untouched) ----
    joblib.dump(selected["model"], CAND / "url_classifier.pkl")
    joblib.dump(char_vectorizer, CAND / "char_vectorizer.pkl")
    joblib.dump(URL_FEATURE_ORDER, CAND / "url_feature_names.pkl")
    joblib.dump(URL_LABEL_MAP, CAND / "label_map.pkl")
    with open(CAND / "selected_threshold.txt", "w") as f:
        f.write(str(selected["threshold"]))

    metadata = {
        "version": "7.6.0-url-char-ngram-candidate",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "phase6_8_prepared",
        "seed": SEED,
        "split": "70/15/15 stratified, random_state=42",
        "note": "CANDIDATE ONLY — production models/ not modified. Approval required before replacing production models.",
        "target_accuracy": TARGET_ACCURACY,
        "target_macro_f1": TARGET_MACRO_F1,
        "target_phishing_recall": TARGET_PHISHING_RECALL,
        "target_benign_fpr": TARGET_BENIGN_FPR,
        "url": {
            "feature_extraction": ("23 structural/lexical features + char 3-4 gram frequency "
                                   f"vector (top {MAX_NGRAM_FEATURES} from TRAIN only)"),
            "feature_order": URL_FEATURE_ORDER,
            "n_structural_features": len(STRUCTURAL_FEATURE_ORDER),
            "n_ngram_features": len(ngram_feature_names),
            "char_ngram_range": list(CHAR_NGRAM_RANGE),
            "classes": ["safe", "phishing"],
            "label_map": URL_LABEL_MAP,
            "selected_algorithm": "xgboost",
            "selected_scale_pos_weight": selected["scale_pos_weight"],
            "selected_threshold": selected["threshold"],
            "threshold_selection": ("validation-only fine grid search (0.01-0.99); "
                                    "maximize phishing recall s.t. macro F1 >= 0.90 "
                                    "and benign FPR < 0.10"),
            "candidates": [
                {
                    "scale_pos_weight": c["scale_pos_weight"],
                    "threshold": c["threshold"],
                    "val": {
                        "phishing_recall": c["val"]["per_class"][str(INTERNAL_PHISHING_LABEL)]["recall"],
                        "macro_f1": c["val"]["macro_f1"],
                        "accuracy": c["val"]["accuracy"],
                        "benign_fpr": c["val"]["benign_fpr"],
                    },
                    "test": {
                        "phishing_recall": c["test"]["per_class"][str(INTERNAL_PHISHING_LABEL)]["recall"],
                        "macro_f1": c["test"]["macro_f1"],
                        "accuracy": c["test"]["accuracy"],
                        "benign_fpr": c["test"]["benign_fpr"],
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
            "all_mandatory_targets_pass_on_test": bool(all_pass),
        },
    }
    write_json(metadata, CAND / "training_metadata.json")

    print(f"\nCandidates saved to: {CAND}")
    print(f"Production models/ NOT touched.")
    print(f"Elapsed: {round(time.time()-T0,1)}s")
    print("STOPPED — awaiting explicit approval before replacing production models/.")


if __name__ == "__main__":
    main()
