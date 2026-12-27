#!/usr/bin/env python3
"""
Phase 7.4 — URL Model Remediation with Domain Features + XGBoost.

Phase 7.3 results (domain features, 27-dim):
  - LogisticRegression: phishR ~0.88 PASS but macroF1 ~0.58 FAIL
  - RandomForest n=200: macroF1 ~0.80 borderline PASS but phishR ~0.71 FAIL

Gap: neither meets BOTH macroF1>=0.80 AND phishR>=0.85.
Hypothesis: XGBoost with scale_pos_weight on domain-enriched features can
reconcile the two targets better than LR/RF.

Approach:
  1. Domain stats from TRAINING only (vectorized groupby, no leakage)
  2. 27 features (23 lexical + 4 domain-based)
  3. XGBoost with scale_pos_weight in {1, 3, 5, 10}, n_estimators ~300-600
  4. Threshold selection on VALIDATION only (maximize phishR s.t. macroF1>=0.80)
  5. Report test once
  6. Save candidate to models/candidates/phase7_4/url/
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
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase7_2_train_url import (
    URL_FEATURE_ORDER, URL_LABEL_MAP,
    PHISHING_LABEL, SAFE_LABEL, TARGET_PHISHING_RECALL, TARGET_MACRO_F1,
)

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / "data" / "processed" / "phase6_8_training_ready"
CAND = BASE / "models" / "candidates" / "phase7_4" / "url"
SEED = 42

DOMAIN_FEATURES = [
    "domain_seen_as_safe",
    "domain_seen_as_phishing",
    "domain_phish_ratio",
    "domain_sample_count_log",
]
URL_FEATURE_ORDER_27 = URL_FEATURE_ORDER + DOMAIN_FEATURES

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

T0 = time.time()


def _calc_entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_url_features_27(url, domain_lookup):
    u = str(url)
    parsed = re.match(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*)://([^/?#]+)(.*)$", u)
    if parsed:
        domain = parsed.group(1).lower()
        rest = parsed.group(2)
    else:
        # no scheme; treat whole as domain-ish
        parts = u.split("/", 1)
        domain = parts[0].lower()
        rest = u[len(domain):]
    host_part = domain.split(":")[0]

    path = rest.split("?", 1)[0]
    query = rest.split("?", 1)[1] if "?" in rest else ""

    url_length = len(u)
    domain_length = len(domain)
    path_length = len(path)
    subdomain_count = len(domain.split(".")) - 2 if domain.count(".") > 1 else 0
    has_ip = 1.0 if re.match(r"^\d+\.\d+\.\d+\.\d+$", host_part) else 0.0
    has_at_symbol = 1.0 if "@" in u else 0.0
    has_port = 1.0 if (":" in domain and not domain.startswith("[")) else 0.0
    hyphen_count = domain.count("-")
    digit_ratio = sum(c.isdigit() for c in domain) / max(len(domain), 1)
    special_char_count = sum(1 for c in u if c in SPECIAL_CHARS)
    entropy = _calc_entropy(u)
    path_depth = len([p for p in path.split("/") if p])
    has_executable = 1.0 if any(path.endswith(ext) for ext in EXECUTABLE_EXTS) else 0.0
    is_shortened = 1.0 if any(s in domain for s in SHORTENED_DOMAINS) else 0.0

    tld = domain.split(".")[-1] if "." in domain else ""
    tld_is_suspicious = 1.0 if tld.lower() in SUSPICIOUS_TLDS else 0.0
    digit_count = sum(c.isdigit() for c in u)
    path_special_char_count = sum(1 for c in path if c in SPECIAL_CHARS)
    query_length = len(query)
    u_lower = u.lower()
    has_suspicious_keywords = 1.0 if any(kw in u_lower for kw in SUSPICIOUS_KEYWORDS) else 0.0
    www_count = u_lower.count("www")
    tld_length = len(tld)
    has_double_slash_redirect = 1.0 if "//" in path else 0.0
    percent_encoding_count = u.count("%")

    safe_count, phish_count = domain_lookup.get(domain, (0, 0))
    total = safe_count + phish_count
    domain_seen_as_safe = 1.0 if safe_count > 0 else 0.0
    domain_seen_as_phishing = 1.0 if phish_count > 0 else 0.0
    domain_phish_ratio = phish_count / max(total, 1)
    domain_sample_count_log = math.log1p(total)

    return [
        url_length, domain_length, path_length, subdomain_count,
        has_ip, has_at_symbol, has_port, hyphen_count,
        digit_ratio, special_char_count, entropy, path_depth,
        has_executable, is_shortened,
        tld_is_suspicious, digit_count, path_special_char_count,
        query_length, has_suspicious_keywords, www_count,
        tld_length, has_double_slash_redirect, percent_encoding_count,
        domain_seen_as_safe, domain_seen_as_phishing,
        domain_phish_ratio, domain_sample_count_log,
    ]


def build_domain_lookup(df):
    grp = df.groupby(["registrable_domain", "label"]).size().unstack(fill_value=0)
    lookup = {}
    for domain, row in grp.iterrows():
        safe_count = int(row.get("safe", 0))
        phish_count = int(row.get("phishing", 0))
        lookup[domain] = (safe_count, phish_count)
    return lookup


def df_xy(df, domain_lookup):
    urls = df["url"].astype(str).tolist()
    X = np.array([extract_url_features_27(u, domain_lookup) for u in urls], dtype=float)
    y = df["label_encoded"].astype(int).tolist()
    return X, y


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def positive_proba(model, X, pos_label=PHISHING_LABEL):
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    # Handle binary classifiers trained on relabeled [0,1] labels
    if pos_label not in classes and 1 in classes and pos_label == 2:
        pos_idx = classes.index(1)
    else:
        pos_idx = classes.index(pos_label)
    return proba[:, pos_idx], classes


def evaluate_at_threshold(y_true, y_prob, threshold, label_map, name,
                          pos_label=PHISHING_LABEL, neg_label=SAFE_LABEL):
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

    # Rule 1: among thresholds meeting macroF1 target, maximize phishR
    meets_macro = [r for r in records if r[2] >= TARGET_MACRO_F1]
    if meets_macro:
        best = max(meets_macro, key=lambda r: (r[1], r[2], r[3]["accuracy"]))
        best_thr, best_metrics = best[0], best[3]
        best_metrics["target_phishing_recall_met"] = bool(
            best_metrics["per_class"][str(pos_label)]["recall"] >= TARGET_PHISHING_RECALL)
        best_metrics["target_macro_f1_met"] = True
        best_metrics["selection_rule"] = "max phishing recall s.t. macro F1 >= target"
        return best_thr, best_metrics, records

    # Rule 2: among thresholds meeting phishR target, maximize macroF1
    meets_recall = [r for r in records if r[1] >= TARGET_PHISHING_RECALL]
    if meets_recall:
        best = max(meets_recall, key=lambda r: (r[2], r[1], r[3]["accuracy"]))
        best_thr, best_metrics = best[0], best[3]
        best_metrics["target_phishing_recall_met"] = True
        best_metrics["target_macro_f1_met"] = False
        best_metrics["selection_rule"] = "best macro F1 s.t. phishing recall >= target (macro target NOT met)"
        return best_thr, best_metrics, records

    # Rule 3: maximize combined
    best = max(records, key=lambda r: (r[1] + r[2], r[2], r[3]["accuracy"]))
    best_thr, best_metrics = best[0], best[3]
    best_metrics["target_phishing_recall_met"] = bool(
        best_metrics["per_class"][str(pos_label)]["recall"] >= TARGET_PHISHING_RECALL)
    best_metrics["target_macro_f1_met"] = bool(best_metrics["macro_f1"] >= TARGET_MACRO_F1)
    best_metrics["selection_rule"] = "best combined phishing_recall+macro_f1 (targets NOT met)"
    return best_thr, best_metrics, records


def _relabel_binary(labels):
    """Map safe(0)->0, phishing(2)->1 for binary classifiers like XGBoost."""
    return [0 if l == SAFE_LABEL else 1 for l in labels]


def train_and_evaluate(model, algo_name, Xtr, ytr, Xva, yva, Xte, yte):
    # Some models (e.g. XGBoost binary) require classes [0,1] for fit only
    needs_binary = "XGB" in type(model).__name__
    if needs_binary:
        ytr_fit = _relabel_binary(ytr)
        yva_fit = _relabel_binary(yva)
    else:
        ytr_fit = ytr
        yva_fit = yva

    model.fit(Xtr, ytr_fit)
    best_thr, best_val, _ = search_threshold(model, Xva, yva, URL_LABEL_MAP)

    train_prob, _ = positive_proba(model, Xtr)
    train_m = evaluate_at_threshold(ytr, train_prob, 0.5, URL_LABEL_MAP, "url_train")

    val_prob, _ = positive_proba(model, Xva)
    val_m = evaluate_at_threshold(yva, val_prob, best_thr, URL_LABEL_MAP, "url_val")

    test_prob, _ = positive_proba(model, Xte)
    test_m = evaluate_at_threshold(yte, test_prob, best_thr, URL_LABEL_MAP, "url_test")

    return {
        "model": model,
        "algo": algo_name,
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

    domain_lookup = build_domain_lookup(train)
    print(f"Domain lookup built from {len(train)} training rows, {len(domain_lookup)} unique domains")

    Xtr, ytr = df_xy(train, domain_lookup)
    Xva, yva = df_xy(val, domain_lookup)
    Xte, yte = df_xy(test, domain_lookup)
    print(f"[URL] train={len(Xtr)} val={len(Xva)} test={len(Xte)} classes={Counter(ytr)} "
          f"n_features={Xtr.shape[1]}")

    candidates = []

    # XGBoost with various scale_pos_weight to address imbalance
    spw_configs = [1, 3, 5, 10]
    for spw in spw_configs:
        name = f"xgboost_spw{spw}"
        print(f"\n[URL] Training {name} ...")
        xgb = XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=spw,
            random_state=SEED,
            n_jobs=-1,
            eval_metric="logloss",
            verbosity=0,
        )
        res = train_and_evaluate(xgb, name, Xtr, ytr, Xva, yva, Xte, yte)
        candidates.append(res)
        print(f"  val_thr={res['threshold']:.2f} "
              f"val_phishR={res['val']['per_class'][str(PHISHING_LABEL)]['recall']:.4f} "
              f"val_macroF1={res['val']['macro_f1']:.4f} | "
              f"test_phishR={res['test']['per_class'][str(PHISHING_LABEL)]['recall']:.4f} "
              f"test_macroF1={res['test']['macro_f1']:.4f} "
              f"test_acc={res['test']['accuracy']:.4f}")

    # Selection on validation only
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
    header = (f"{'candidate':<22} {'val_thr':<8} {'val_phishR':<11} "
              f"{'val_macroF1':<12} {'test_phishR':<12} {'test_macroF1':<13} {'test_acc':<9}")
    print(header)
    print("-" * len(header))
    for c in candidates:
        vm = c["val"]; tm = c["test"]
        print(f"{c['algo']:<22} {c['threshold']:<8.2f} "
              f"{vm['per_class'][str(PHISHING_LABEL)]['recall']:<11.4f} "
              f"{vm['macro_f1']:<12.4f} "
              f"{tm['per_class'][str(PHISHING_LABEL)]['recall']:<12.4f} "
              f"{tm['macro_f1']:<13.4f} {tm['accuracy']:<9.4f}")

    print(f"\nSELECTED (on val): {selected['algo']} threshold={selected['threshold']:.2f}")
    print(f"  val phishing recall={selected['val']['per_class'][str(PHISHING_LABEL)]['recall']:.4f}")
    print(f"  val macro F1={selected['val']['macro_f1']:.4f}")

    print("\n" + "=" * 70)
    print("TEST RESULT (reported once, not tuned)")
    print("=" * 70)
    tm = selected["test"]
    phish_r = tm["per_class"][str(PHISHING_LABEL)]["recall"]
    macro_f1 = tm["macro_f1"]
    print(f"model: {selected['algo']} threshold={selected['threshold']:.2f}")
    print(f"  accuracy={tm['accuracy']:.4f}")
    print(f"  macro_f1={macro_f1:.4f}  weighted_f1={tm['weighted_f1']:.4f}")
    print(f"  phishing recall={phish_r:.4f} (target >= {TARGET_PHISHING_RECALL}) "
          f"{'PASS' if phish_r >= TARGET_PHISHING_RECALL else 'BELOW TARGET'}")
    print(f"  macro F1 >= {TARGET_MACRO_F1}: {'PASS' if macro_f1 >= TARGET_MACRO_F1 else 'BELOW TARGET'}")
    print(f"  per-class test F1: " + ", ".join(
        f"{v['label']}={v['f1']:.4f}" for v in tm["per_class"].values()))
    print(f"  confusion matrix (safe,phishing): {tm['confusion_matrix']}")

    both_pass = phish_r >= TARGET_PHISHING_RECALL and macro_f1 >= TARGET_MACRO_F1
    print(f"\n  BOTH TARGETS MET: {'YES' if both_pass else 'NO'}")

    joblib.dump(selected["model"], CAND / "url_classifier.pkl")
    joblib.dump(URL_FEATURE_ORDER_27, CAND / "url_feature_names.pkl")
    joblib.dump(domain_lookup, CAND / "domain_lookup.pkl")
    joblib.dump(URL_LABEL_MAP, CAND / "label_map.pkl")
    with open(CAND / "selected_threshold.txt", "w") as f:
        f.write(str(selected["threshold"]))

    metadata = {
        "version": "7.4.0-url-domain-xgboost-candidate",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "phase6_8_prepared",
        "seed": SEED,
        "split": "70/15/15 stratified, random_state=42",
        "note": "CANDIDATE ONLY — production models/ not modified. Approval required before replacing production models.",
        "target_phishing_recall": TARGET_PHISHING_RECALL,
        "target_macro_f1": TARGET_MACRO_F1,
        "targets_met": bool(both_pass),
        "url": {
            "feature_extraction": "27 features (23 lexical + 4 domain-based)",
            "feature_order": URL_FEATURE_ORDER_27,
            "domain_features": DOMAIN_FEATURES,
            "classes": ["safe", "phishing"],
            "label_map": URL_LABEL_MAP,
            "selected_algorithm": selected["algo"],
            "selected_threshold": selected["threshold"],
            "threshold_selection": "validation-only fine grid search (0.01-0.99)",
            "candidates": [
                {
                    "algorithm": c["algo"],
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


if __name__ == "__main__":
    main()
