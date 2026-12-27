#!/usr/bin/env python3
"""Evaluate Phase 7.9 URL candidate: actual metrics + google.com probability."""
import sys
import time
import re
import math
from pathlib import Path
from collections import Counter
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd
import joblib
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)

BASE = Path(__file__).resolve().parent
PREP = BASE / "data" / "processed" / "phase6_8_training_ready"
CAND = BASE / "models" / "candidates" / "phase7_9" / "url"

URL_LABEL_MAP = {"safe": 0, "phishing": 2}
INTERNAL_LABEL_MAP = {"safe": 0, "phishing": 1}
INTERNAL_PHISHING_LABEL = 1
INTERNAL_SAFE_LABEL = 0

TARGET_ACCURACY = 0.90
TARGET_MACRO_F1 = 0.90
TARGET_PHISHING_RECALL = 0.90
TARGET_BENIGN_FPR = 0.10

STRUCTURAL_FEATURE_ORDER = [
    "url_length", "domain_length", "path_length", "subdomain_count",
    "has_ip", "has_at_symbol", "has_port", "hyphen_count",
    "digit_ratio", "special_char_count", "entropy",
    "path_depth", "has_executable", "is_shortened",
    "tld_is_suspicious", "digit_count", "path_special_char_count",
    "query_length", "has_suspicious_keywords", "www_count", "tld_length",
    "has_double_slash_redirect", "percent_encoding_count",
    "has_https", "num_dots", "num_slashes", "num_query_params",
    "path_has_extension", "domain_has_digit", "has_www_prefix",
    "tld_is_common", "path_length_ratio", "query_has_suspicious",
    "path_is_empty", "has_query", "has_fragment",
    "domain_token_count", "domain_length_ratio",
    "path_depth_ratio", "query_length_ratio",
    "is_bare_domain", "has_path", "num_subdomains_exact",
]
N_STRUCT = len(STRUCTURAL_FEATURE_ORDER)

SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "link", "review",
    "country", "kim", "loan", "win", "download", "stream", "racing", "bid",
    "party", "accountant", "date", "faith",
}
COMMON_TLDS = {"com", "org", "net", "edu", "gov", "io", "co", "uk", "de", "fr", "jp"}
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


def _calc_entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_structural_features(url):
    u = str(url)
    m = re.match(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*)://([^/?#]+)(.*)$", u)
    if m:
        domain = m.group(1).lower()
        rest = m.group(2)
        scheme = u.split("://", 1)[0].lower() if "://" in u else ""
    else:
        parts = u.split("/", 1)
        domain = parts[0].lower()
        rest = u[len(domain):]
        scheme = ""
    path = rest.split("?", 1)[0]
    query = rest.split("?", 1)[1] if "?" in rest else ""
    fragment = ""
    if "#" in rest:
        base = rest
        if "?" in base:
            path_part, qf = base.split("?", 1)
            if "#" in qf:
                query, fragment = qf.split("#", 1)
            else:
                query = qf
        else:
            if "#" in base:
                path, fragment = base.split("#", 1)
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
    try:
        num_query_params = len(parse_qs(query)) if query else 0
    except Exception:
        num_query_params = 0
    num_dots = u.count(".")
    num_slashes = u.count("/")
    path_has_extension = 1.0 if ("." in path.split("/")[-1] if path.split("/") else False) else 0.0
    domain_has_digit = 1.0 if any(c.isdigit() for c in domain) else 0.0
    has_www_prefix = 1.0 if domain.startswith("www.") else 0.0
    tld_is_common = 1.0 if tld.lower() in COMMON_TLDS else 0.0
    path_length_ratio = path_length / max(url_length, 1)
    query_has_suspicious = 1.0 if any(kw in query.lower() for kw in SUSPICIOUS_KEYWORDS) else 0.0
    has_https = 1.0 if scheme == "https" else 0.0

    path_is_empty = 1.0 if (path == "" or path == "/") else 0.0
    has_query_flag = 1.0 if query != "" else 0.0
    has_fragment_flag = 1.0 if fragment != "" else 0.0
    domain_token_count = float(len(domain.split(".")))
    domain_length_ratio = domain_length / max(url_length, 1)
    path_depth_ratio = path_depth / max(url_length, 1) if url_length > 0 else 0.0
    query_length_ratio = query_length / max(url_length, 1)
    is_bare_domain = 1.0 if (path in ("", "/") and query == "" and fragment == "") else 0.0
    has_path_flag = 1.0 if path not in ("", "/") else 0.0
    num_subdomains_exact = float(max(0, domain.count(".")))

    return {
        "url_length": url_length, "domain_length": domain_length, "path_length": path_length,
        "subdomain_count": subdomain_count, "has_ip": has_ip, "has_at_symbol": has_at_symbol,
        "has_port": has_port, "hyphen_count": hyphen_count, "digit_ratio": digit_ratio,
        "special_char_count": special_char_count, "entropy": entropy, "path_depth": path_depth,
        "has_executable": has_executable, "is_shortened": is_shortened,
        "tld_is_suspicious": tld_is_suspicious, "digit_count": digit_count,
        "path_special_char_count": path_special_char_count, "query_length": query_length,
        "has_suspicious_keywords": has_suspicious_keywords, "www_count": www_count,
        "tld_length": tld_length, "has_double_slash_redirect": has_double_slash_redirect,
        "percent_encoding_count": percent_encoding_count,
        "has_https": has_https, "num_dots": num_dots, "num_slashes": num_slashes,
        "num_query_params": num_query_params, "path_has_extension": path_has_extension,
        "domain_has_digit": domain_has_digit, "has_www_prefix": has_www_prefix,
        "tld_is_common": tld_is_common, "path_length_ratio": path_length_ratio,
        "query_has_suspicious": query_has_suspicious,
        "path_is_empty": path_is_empty, "has_query": has_query_flag, "has_fragment": has_fragment_flag,
        "domain_token_count": domain_token_count, "domain_length_ratio": domain_length_ratio,
        "path_depth_ratio": path_depth_ratio, "query_length_ratio": query_length_ratio,
        "is_bare_domain": is_bare_domain, "has_path": has_path_flag,
        "num_subdomains_exact": num_subdomains_exact,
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


def positive_proba(model, X, pos_label=INTERNAL_PHISHING_LABEL):
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    pos_idx = classes.index(pos_label)
    return proba[:, pos_idx], classes


def evaluate_at_threshold(y_true, y_prob, threshold, pos_label=INTERNAL_PHISHING_LABEL,
                          neg_label=INTERNAL_SAFE_LABEL):
    y_true_list = y_true if isinstance(y_true, list) else y_true.tolist()
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = np.where(y_prob_arr >= threshold, pos_label, neg_label).tolist()
    acc = accuracy_score(y_true_list, y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_true_list, y_pred, average="macro", zero_division=0)
    labels_present = sorted(set(y_true_list) | set(y_pred))
    cm = confusion_matrix(y_true_list, y_pred, labels=labels_present)
    per_class = {}
    pp, rr, ff, sup = precision_recall_fscore_support(
        y_true_list, y_pred, labels=labels_present, zero_division=0)
    internal_name = {INTERNAL_SAFE_LABEL: "safe", INTERNAL_PHISHING_LABEL: "phishing"}
    for i, lbl in enumerate(labels_present):
        per_class[str(lbl)] = {
            "label": internal_name.get(int(lbl), str(lbl)),
            "precision": float(pp[i]), "recall": float(rr[i]), "f1": float(ff[i]),
            "support": int(sup[i]),
        }
    benign_fpr = 0.0
    if len(labels_present) == 2:
        safe_idx = labels_present.index(neg_label) if neg_label in labels_present else None
        phish_idx = labels_present.index(pos_label) if pos_label in labels_present else None
        if safe_idx is not None and phish_idx is not None:
            total_safe = cm[safe_idx].sum()
            if total_safe > 0:
                fp = cm[safe_idx][phish_idx]
                benign_fpr = float(fp) / float(total_safe)
    return {
        "accuracy": float(acc), "macro_f1": float(f), "macro_precision": float(p), "macro_recall": float(r),
        "benign_fpr": benign_fpr, "confusion_matrix": cm.tolist(),
        "per_class": per_class, "n_samples": int(len(y_true_list)),
    }


def main():
    train = pd.read_csv(PREP / "url" / "url_train.csv")
    val = pd.read_csv(PREP / "url" / "url_val.csv")
    test = pd.read_csv(PREP / "url" / "url_test.csv")
    print(f"train={len(train)} val={len(val)} test={len(test)}")

    print("Extracting structural features ...")
    Xtr_struct = build_structural_matrix(train["url"].astype(str).tolist())
    Xva_struct = build_structural_matrix(val["url"].astype(str).tolist())
    Xte_struct = build_structural_matrix(test["url"].astype(str).tolist())

    print("Loading TF-IDF vectorizer (fit on train only) ...")
    tfidf = joblib.load(CAND / "char_vectorizer.pkl")
    ngram_feature_names = tfidf.get_feature_names_out()
    print(f"  vocab size={len(ngram_feature_names)}")

    Xtr_ngram = tfidf.transform(train["url"].astype(str).tolist())
    Xva_ngram = tfidf.transform(val["url"].astype(str).tolist())
    Xte_ngram = tfidf.transform(test["url"].astype(str).tolist())

    Xtr = hstack([csr_matrix(Xtr_struct), Xtr_ngram]).tocsr()
    Xva = hstack([csr_matrix(Xva_struct), Xva_ngram]).tocsr()
    Xte = hstack([csr_matrix(Xte_struct), Xte_ngram]).tocsr()

    ytr = [INTERNAL_LABEL_MAP[l] for l in train["label"].astype(str).tolist()]
    yva = [INTERNAL_LABEL_MAP[l] for l in val["label"].astype(str).tolist()]
    yte = [INTERNAL_LABEL_MAP[l] for l in test["label"].astype(str).tolist()]

    model = joblib.load(CAND / "url_classifier.pkl")
    threshold = float((CAND / "selected_threshold.txt").read_text().strip())
    print(f"Model classes: {model.classes_}")
    print(f"Selected threshold: {threshold}")

    # Validation metrics at selected threshold
    val_prob, classes = positive_proba(model, Xva)
    val_m = evaluate_at_threshold(yva, val_prob, threshold)
    print(f"\n=== VALIDATION (threshold={threshold}) ===")
    print(f"  accuracy={val_m['accuracy']:.4f} macro_f1={val_m['macro_f1']:.4f}")
    print(f"  phish_recall={val_m['per_class']['1']['recall']:.4f}")
    print(f"  benign_fpr={val_m['benign_fpr']:.4f}")
    print(f"  CM={val_m['confusion_matrix']}")

    # Test metrics at selected threshold
    test_prob, _ = positive_proba(model, Xte)
    test_m = evaluate_at_threshold(yte, test_prob, threshold)
    print(f"\n=== TEST (threshold={threshold}) ===")
    print(f"  accuracy={test_m['accuracy']:.4f} (target >{TARGET_ACCURACY}) {'PASS' if test_m['accuracy'] > TARGET_ACCURACY else 'FAIL'}")
    print(f"  macro_f1={test_m['macro_f1']:.4f} (target >{TARGET_MACRO_F1}) {'PASS' if test_m['macro_f1'] > TARGET_MACRO_F1 else 'FAIL'}")
    print(f"  phishing_recall={test_m['per_class']['1']['recall']:.4f} (target >{TARGET_PHISHING_RECALL}) {'PASS' if test_m['per_class']['1']['recall'] > TARGET_PHISHING_RECALL else 'FAIL'}")
    print(f"  benign_fpr={test_m['benign_fpr']:.4f} (target <{TARGET_BENIGN_FPR}) {'PASS' if test_m['benign_fpr'] < TARGET_BENIGN_FPR else 'FAIL'}")
    print(f"  CM={test_m['confusion_matrix']}")

    all_pass = (test_m['accuracy'] > TARGET_ACCURACY and test_m['macro_f1'] > TARGET_MACRO_F1
                and test_m['per_class']['1']['recall'] > TARGET_PHISHING_RECALL
                and test_m['benign_fpr'] < TARGET_BENIGN_FPR)
    print(f"\nALL MANDATORY TARGETS PASS ON TEST: {all_pass}")

    # google.com probability check
    print(f"\n=== GOOGLE.COM PROBABILITY CHECK ===")
    feats = extract_structural_features("https://google.com")
    sv = structural_to_vector(feats)
    nv = tfidf.transform(["https://google.com"])
    X = hstack([csr_matrix([sv]), nv]).tocsr()
    proba = model.predict_proba(X)[0]
    classes_list = list(model.classes_)
    phish_idx = classes_list.index(1)
    print(f"  google.com phishing probability: {proba[phish_idx]:.4f}")
    print(f"  classes={classes_list} proba={proba.tolist()}")


if __name__ == "__main__":
    main()
