#!/usr/bin/env python3
"""Phase 7.11 — URL Model Improvement V6: domain char n-grams with max_df filtering.

Root cause of google.com false positive (Phase 7.10): bare `google.com` never
appears as a safe training example, and domain char n-grams are too generic.
Ubiquitous n-grams like `.com`, `com`, `.c` crowd the top-1000 domain vocab by
raw term frequency, so domain-specific signals (e.g. `googl`, `oogle`) never
enter the vocabulary. The model has no discriminative "google.com is safe"
signal.

Genuine fix (attempt 3, materially different from 7.10):
- Domain char n-gram vectorizer: max_features=2000 + max_df=0.80 (drop n-grams
  appearing in >80% of training domains, e.g. `.com`) so distinctive domain
  n-grams surface. min_df=2 to keep only reproducible signals.
- Full-URL char n-grams: max_features=3000 + max_df=0.90.
- 43 structural features (unchanged from 7.10).
- Threshold selected on VALIDATION only. Independent test evaluated once.
- No domain allowlists, no fabricated counts, no test-set tuning.

Production models/ untouched.
"""
import sys
import time
import re
import math
import json
from pathlib import Path
from collections import Counter
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd
import joblib
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / "data" / "processed" / "phase6_8_training_ready"
CAND = BASE / "models" / "candidates" / "phase7_11" / "url"
SEED = 42

URL_LABEL_MAP = {"safe": 0, "phishing": 2}
INTERNAL_LABEL_MAP = {"safe": 0, "phishing": 1}
INTERNAL_PHISHING_LABEL = 1
INTERNAL_SAFE_LABEL = 0

TARGET_ACCURACY = 0.90
TARGET_MACRO_F1 = 0.90
TARGET_PHISHING_RECALL = 0.90
TARGET_BENIGN_FPR = 0.10
VAL_FPR_MARGIN = 0.08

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

CHAR_NGRAM_RANGE = (2, 5)
MAX_FULL_NGRAM_FEATURES = 3000
MAX_DOMAIN_NGRAM_FEATURES = 5000

T0 = time.time()


def _calc_entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _extract_domain(url):
    u = str(url)
    m = re.match(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*)://([^/?#]+)(.*)$", u)
    if m:
        domain = m.group(1).lower()
    else:
        parts = u.split("/", 1)
        domain = parts[0].lower()
    return domain.split(":")[0]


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


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def positive_proba(model, X, pos_label=INTERNAL_PHISHING_LABEL):
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    pos_idx = classes.index(pos_label)
    return proba[:, pos_idx], classes


def evaluate_at_threshold(y_true, y_prob, threshold, label_map, name,
                          pos_label=INTERNAL_PHISHING_LABEL, neg_label=INTERNAL_SAFE_LABEL):
    y_true_list = y_true if isinstance(y_true, list) else y_true.tolist()
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = np.where(y_prob_arr >= threshold, pos_label, neg_label).tolist()
    acc = accuracy_score(y_true_list, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_list, y_pred, average="macro", zero_division=0
    )
    labels_present = sorted(set(y_true_list) | set(y_pred))
    cm = confusion_matrix(y_true_list, y_pred, labels=labels_present)
    per_class = {}
    p, r, f, sup = precision_recall_fscore_support(
        y_true_list, y_pred, labels=labels_present, zero_division=0
    )
    inv_backend = {v: k for k, v in label_map.items()}
    internal_name = {INTERNAL_SAFE_LABEL: "safe", INTERNAL_PHISHING_LABEL: "phishing"}
    for i, lbl in enumerate(labels_present):
        per_class[str(lbl)] = {
            "label": inv_backend.get(int(lbl), internal_name.get(int(lbl), str(lbl))),
            "precision": float(p[i]), "recall": float(r[i]),
            "f1": float(f[i]), "support": int(sup[i]),
        }
    benign_fpr = 0.0
    if len(labels_present) == 2:
        safe_idx = labels_present.index(neg_label) if neg_label in labels_present else None
        phish_idx = labels_present.index(pos_label) if pos_label in labels_present else None
        if safe_idx is not None:
            total_safe = cm[safe_idx].sum()
            if total_safe > 0 and phish_idx is not None:
                fp = cm[safe_idx][phish_idx]
                benign_fpr = float(fp) / float(total_safe)
    return {
        "model": name, "threshold": float(threshold), "accuracy": float(acc),
        "macro_precision": float(precision), "macro_recall": float(recall),
        "macro_f1": float(f1), "benign_fpr": benign_fpr,
        "labels": [inv_backend.get(int(l), internal_name.get(int(l), str(l))) for l in labels_present],
        "confusion_matrix": cm.tolist(), "per_class": per_class,
        "n_samples": int(len(y_true_list)),
    }


def search_threshold(model, X_val, y_val, label_map, pos_label=INTERNAL_PHISHING_LABEL,
                     neg_label=INTERNAL_SAFE_LABEL):
    y_prob, _ = positive_proba(model, X_val, pos_label)
    y_list = y_val if isinstance(y_val, list) else y_val.tolist()
    thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    records = []
    for thr in thresholds:
        m = evaluate_at_threshold(y_list, y_prob, thr, label_map,
                                  f"url_val_thr{thr:.2f}", pos_label=pos_label, neg_label=neg_label)
        phish_recall = m["per_class"][str(pos_label)]["recall"]
        macro_f1 = m["macro_f1"]
        benign_fpr = m["benign_fpr"]
        records.append((thr, phish_recall, macro_f1, benign_fpr, m))
    meets_both = [r for r in records if r[2] >= TARGET_MACRO_F1 and r[3] < VAL_FPR_MARGIN]
    if meets_both:
        best = max(meets_both, key=lambda r: (r[1], r[2], r[4]["accuracy"]))
        best_thr, best_metrics = best[0], best[4]
        best_metrics["target_phishing_recall_met"] = bool(best_metrics["per_class"][str(pos_label)]["recall"] >= TARGET_PHISHING_RECALL)
        best_metrics["target_macro_f1_met"] = True
        best_metrics["target_benign_fpr_met"] = True
        best_metrics["target_accuracy_met"] = bool(best_metrics["accuracy"] >= TARGET_ACCURACY)
        best_metrics["selection_rule"] = "max phishing recall s.t. macro F1 >= 0.90 and val benign FPR < 0.08"
        return best_thr, best_metrics, records
    meets_macro = [r for r in records if r[2] >= TARGET_MACRO_F1]
    if meets_macro:
        best = max(meets_macro, key=lambda r: (r[1], r[2], r[4]["accuracy"]))
        best_thr, best_metrics = best[0], best[4]
        best_metrics["target_phishing_recall_met"] = bool(best_metrics["per_class"][str(pos_label)]["recall"] >= TARGET_PHISHING_RECALL)
        best_metrics["target_macro_f1_met"] = True
        best_metrics["target_benign_fpr_met"] = False
        best_metrics["target_accuracy_met"] = bool(best_metrics["accuracy"] >= TARGET_ACCURACY)
        best_metrics["selection_rule"] = "max phishing recall s.t. macro F1 >= 0.90 (val FPR target NOT met)"
        return best_thr, best_metrics, records
    best = max(records, key=lambda r: (r[1] + r[2], r[2], r[4]["accuracy"]))
    best_thr, best_metrics = best[0], best[4]
    best_metrics["target_phishing_recall_met"] = bool(best_metrics["per_class"][str(pos_label)]["recall"] >= TARGET_PHISHING_RECALL)
    best_metrics["target_macro_f1_met"] = bool(best_metrics["macro_f1"] >= TARGET_MACRO_F1)
    best_metrics["target_benign_fpr_met"] = bool(best_metrics["benign_fpr"] < TARGET_BENIGN_FPR)
    best_metrics["target_accuracy_met"] = bool(best_metrics["accuracy"] >= TARGET_ACCURACY)
    best_metrics["selection_rule"] = "best combined phishing_recall+macro_f1 (targets NOT met)"
    return best_thr, best_metrics, records


def train_url_candidate(scale_pos_weight, Xtr, ytr, Xva, yva, Xte, yte):
    model = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.7, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=5.0,
        scale_pos_weight=scale_pos_weight, random_state=SEED,
        n_jobs=2, tree_method="hist", eval_metric="logloss",
    )
    model.fit(Xtr, ytr)
    best_thr, best_val, _ = search_threshold(model, Xva, yva, URL_LABEL_MAP)
    train_prob, _ = positive_proba(model, Xtr)
    train_m = evaluate_at_threshold(ytr, train_prob, 0.5, URL_LABEL_MAP, "url_train")
    val_prob, _ = positive_proba(model, Xva)
    val_m = evaluate_at_threshold(yva, val_prob, best_thr, URL_LABEL_MAP, "url_val")
    test_prob, _ = positive_proba(model, Xte)
    test_m = evaluate_at_threshold(yte, test_prob, best_thr, URL_LABEL_MAP, "url_test")
    return {"model": model, "scale_pos_weight": scale_pos_weight, "threshold": best_thr,
            "train": train_m, "val": val_m, "test": test_m}


def main():
    CAND.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(PREP / "url" / "url_train.csv")
    val = pd.read_csv(PREP / "url" / "url_val.csv")
    test = pd.read_csv(PREP / "url" / "url_test.csv")
    print(f"[URL] train={len(train)} val={len(val)} test={len(test)}")

    print("[URL] Extracting structural features ...")
    Xtr_struct = build_structural_matrix(train["url"].astype(str).tolist())
    Xva_struct = build_structural_matrix(val["url"].astype(str).tolist())
    Xte_struct = build_structural_matrix(test["url"].astype(str).tolist())

    print(f"[URL] Fitting full-URL TF-IDF char {CHAR_NGRAM_RANGE}-gram vectorizer on TRAIN only (max_df=0.90) ...")
    tfidf_full = TfidfVectorizer(
        analyzer="char", ngram_range=CHAR_NGRAM_RANGE,
        max_features=MAX_FULL_NGRAM_FEATURES, sublinear_tf=True,
        dtype=np.float32, max_df=0.90, min_df=2,
    )
    tfidf_full.fit(train["url"].astype(str).tolist())
    full_ngram_names = tfidf_full.get_feature_names_out()
    print(f"      full vocab size={len(full_ngram_names)}")

    train_domains = [_extract_domain(u) for u in train["url"].astype(str).tolist()]
    val_domains = [_extract_domain(u) for u in val["url"].astype(str).tolist()]
    test_domains = [_extract_domain(u) for u in test["url"].astype(str).tolist()]

    print(f"[URL] Fitting domain-only TF-IDF char {CHAR_NGRAM_RANGE}-gram vectorizer on TRAIN domains only "
          f"(max_df=0.80, max_features={MAX_DOMAIN_NGRAM_FEATURES}) ...")
    tfidf_domain = TfidfVectorizer(
        analyzer="char", ngram_range=CHAR_NGRAM_RANGE,
        max_features=MAX_DOMAIN_NGRAM_FEATURES, sublinear_tf=True,
        dtype=np.float32, max_df=0.80, min_df=2,
    )
    tfidf_domain.fit(train_domains)
    domain_ngram_names = tfidf_domain.get_feature_names_out()
    print(f"      domain vocab size={len(domain_ngram_names)}")

    Xtr_full_ngram = tfidf_full.transform(train["url"].astype(str).tolist())
    Xva_full_ngram = tfidf_full.transform(val["url"].astype(str).tolist())
    Xte_full_ngram = tfidf_full.transform(test["url"].astype(str).tolist())

    Xtr_domain_ngram = tfidf_domain.transform(train_domains)
    Xva_domain_ngram = tfidf_domain.transform(val_domains)
    Xte_domain_ngram = tfidf_domain.transform(test_domains)

    Xtr = hstack([csr_matrix(Xtr_struct), Xtr_full_ngram, Xtr_domain_ngram]).tocsr()
    Xva = hstack([csr_matrix(Xva_struct), Xva_full_ngram, Xva_domain_ngram]).tocsr()
    Xte = hstack([csr_matrix(Xte_struct), Xte_full_ngram, Xte_domain_ngram]).tocsr()

    ytr = [INTERNAL_LABEL_MAP[l] for l in train["label"].astype(str).tolist()]
    yva = [INTERNAL_LABEL_MAP[l] for l in val["label"].astype(str).tolist()]
    yte = [INTERNAL_LABEL_MAP[l] for l in test["label"].astype(str).tolist()]

    URL_FEATURE_ORDER = (STRUCTURAL_FEATURE_ORDER
                         + [f"char_ngram:{g}" for g in full_ngram_names]
                         + [f"domain_ngram:{g}" for g in domain_ngram_names])
    print(f"[URL] total features = {len(URL_FEATURE_ORDER)} "
          f"(struct={N_STRUCT} full={len(full_ngram_names)} domain={len(domain_ngram_names)})")

    candidates = []
    for spw in [2, 3, 5]:
        name = f"xgboost_reg_tfidf_spw{spw}"
        print(f"\n[URL] Training {name} ...")
        res = train_url_candidate(spw, Xtr, ytr, Xva, yva, Xte, yte)
        candidates.append(res)
        tm = res["test"]
        phish_r = tm["per_class"][str(INTERNAL_PHISHING_LABEL)]["recall"]
        print(f"  val_thr={res['threshold']:.2f} val_phishR={res['val']['per_class'][str(INTERNAL_PHISHING_LABEL)]['recall']:.4f} "
              f"val_macroF1={res['val']['macro_f1']:.4f} val_fpr={res['val']['benign_fpr']:.4f} | "
              f"test_phishR={phish_r:.4f} test_macroF1={tm['macro_f1']:.4f} test_acc={tm['accuracy']:.4f} test_fpr={tm['benign_fpr']:.4f}")

    def selection_key(c):
        vm = c["val"]
        phish_r = vm["per_class"][str(INTERNAL_PHISHING_LABEL)]["recall"]
        macro_f1 = vm["macro_f1"]
        benign_fpr = vm["benign_fpr"]
        acc = vm["accuracy"]
        all_targets = (phish_r >= TARGET_PHISHING_RECALL and macro_f1 >= TARGET_MACRO_F1
                       and benign_fpr < VAL_FPR_MARGIN and acc >= TARGET_ACCURACY)
        return (all_targets, phish_r, macro_f1, -benign_fpr, acc)

    candidates.sort(key=selection_key, reverse=True)
    selected = candidates[0]

    print("\n" + "=" * 70)
    print("TEST RESULT (reported once, not tuned)")
    print("=" * 70)
    tm = selected["test"]
    phish_r = tm["per_class"][str(INTERNAL_PHISHING_LABEL)]["recall"]
    macro_f1 = tm["macro_f1"]
    acc = tm["accuracy"]
    benign_fpr = tm["benign_fpr"]
    print(f"model: xgboost_reg_tfidf_spw{selected['scale_pos_weight']} threshold={selected['threshold']:.2f}")
    print(f"  accuracy={acc:.4f} (target > {TARGET_ACCURACY}) {'PASS' if acc > TARGET_ACCURACY else 'BELOW TARGET'}")
    print(f"  macro_f1={macro_f1:.4f} (target > {TARGET_MACRO_F1}) {'PASS' if macro_f1 > TARGET_MACRO_F1 else 'BELOW TARGET'}")
    print(f"  phishing recall={phish_r:.4f} (target > {TARGET_PHISHING_RECALL}) {'PASS' if phish_r > TARGET_PHISHING_RECALL else 'BELOW TARGET'}")
    print(f"  benign_fpr={benign_fpr:.4f} (target < {TARGET_BENIGN_FPR}) {'PASS' if benign_fpr < TARGET_BENIGN_FPR else 'BELOW TARGET'}")
    print(f"  confusion matrix: {tm['confusion_matrix']}")

    all_pass = (acc > TARGET_ACCURACY and macro_f1 > TARGET_MACRO_F1
                and phish_r > TARGET_PHISHING_RECALL and benign_fpr < TARGET_BENIGN_FPR)
    print(f"\nALL MANDATORY TARGETS PASS ON TEST: {all_pass}")

    # Save candidate
    joblib.dump(selected["model"], CAND / "url_classifier.pkl")
    joblib.dump(tfidf_full, CAND / "char_vectorizer.pkl")
    joblib.dump(tfidf_domain, CAND / "domain_vectorizer.pkl")
    joblib.dump(URL_FEATURE_ORDER, CAND / "url_feature_names.pkl")
    joblib.dump(URL_LABEL_MAP, CAND / "label_map.pkl")
    with open(CAND / "selected_threshold.txt", "w") as f:
        f.write(str(selected["threshold"]))
    metadata = {
        "version": "7.11.0-url-domain-ngram-maxdf-candidate",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "phase6_8_prepared",
        "seed": SEED,
        "split": "70/15/15 stratified, random_state=42",
        "note": "CANDIDATE ONLY — production models/ not modified. Attempt 3: domain char n-grams with max_df filtering to surface distinctive domain signals.",
        "target_accuracy": TARGET_ACCURACY,
        "target_macro_f1": TARGET_MACRO_F1,
        "target_phishing_recall": TARGET_PHISHING_RECALL,
        "target_benign_fpr": TARGET_BENIGN_FPR,
        "url": {
            "feature_extraction": ("43 structural + TF-IDF char 2-5 gram full-URL "
                                   f"(top {MAX_FULL_NGRAM_FEATURES}, max_df=0.90) + TF-IDF char 2-5 gram domain-only "
                                   f"(top {MAX_DOMAIN_NGRAM_FEATURES}, max_df=0.80)"),
            "n_structural_features": N_STRUCT,
            "n_full_ngram_features": len(full_ngram_names),
            "n_domain_ngram_features": len(domain_ngram_names),
            "n_total_features": len(URL_FEATURE_ORDER),
            "char_ngram_range": list(CHAR_NGRAM_RANGE),
            "label_map": URL_LABEL_MAP,
            "selected_scale_pos_weight": selected["scale_pos_weight"],
            "selected_threshold": selected["threshold"],
            "all_mandatory_targets_pass_on_test": bool(all_pass),
        },
    }
    write_json(metadata, CAND / "training_metadata.json")
    print(f"\nCandidates saved to: {CAND}")
    print(f"Production models/ NOT touched.")
    print(f"Elapsed: {round(time.time()-T0,1)}s")
    print("STOPPED — awaiting explicit approval before replacing production models/.")

    # google.com probability check
    print("\n" + "=" * 70)
    print("GOOGLE.COM PROBABILITY CHECK (candidate)")
    print("=" * 70)
    _model = selected["model"]
    for url in ["https://google.com", "https://www.google.com"]:
        _feats = extract_structural_features(url)
        _sv = structural_to_vector(_feats)
        _nv_full = tfidf_full.transform([url])
        _nv_domain = tfidf_domain.transform([_extract_domain(url)])
        _X = hstack([csr_matrix([_sv]), _nv_full, _nv_domain]).tocsr()
        _proba = _model.predict_proba(_X)[0]
        _classes = list(_model.classes_)
        _phish_idx = _classes.index(1)
        print(f"  {url}: phishing probability={_proba[_phish_idx]:.4f} classes={_classes}")


if __name__ == "__main__":
    main()
