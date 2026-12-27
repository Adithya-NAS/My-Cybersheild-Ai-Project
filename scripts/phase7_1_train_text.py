#!/usr/bin/env python3
"""
Phase 7.1 — TEXT model improvement (candidates only, isolated dir).

Addresses the Phase 7 weakness: spam/scam class imbalance. Phase 7 LogisticRegression
achieved spam recall 0.448 / scam recall 0.580 on test, dragging macro F1 to 0.786.

Plan (per user's Phase 7.1 authorization):
1. Compare LogisticRegression vs calibrated LinearSVC on the VALIDATION split only.
2. Apply class_weight='balanced' to address imbalance.
3. Select the best candidate on validation, then report once on TEST (no test tuning).
4. Target: spam recall >= 0.80 while maintaining strong macro F1.

Evaluation rules honored:
- Fit preprocessing/models on TRAIN only.
- Select model / threshold using VALIDATION only.
- Do NOT repeatedly tune against TEST.
- Preserve original datasets and production models/. Save to models/candidates/phase7_1/.
"""

import os
import re
import json
import time
import hashlib
import math
import warnings
from pathlib import Path
from collections import Counter
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / "data" / "processed" / "phase6_8_training_ready"
CAND = BASE / "models" / "candidates" / "phase7_1"
SEED = 42

# Backend label encodings
TEXT_LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}
INVERSE_MAP = {v: k for k, v in TEXT_LABEL_MAP.items()}

T0 = time.time()
TARGET_SPAM_RECALL = 0.80


def norm_text(s):
    if s is None:
        return ""
    return re.sub(r"\s+", " ", str(s).lower().strip())


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_clf(model, X, y, label_map, name):
    """Full metrics dict: overall + per-class + confusion matrix."""
    y_pred = model.predict(X)
    y_list = y.tolist() if hasattr(y, "tolist") else list(y)
    pred_list = y_pred.tolist() if hasattr(y_pred, "tolist") else list(y_pred)

    acc = accuracy_score(y_list, pred_list)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_list, pred_list, average="macro", zero_division=0
    )
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_list, pred_list, average="weighted", zero_division=0
    )

    labels_present = sorted(set(y_list) | set(pred_list))
    cm = confusion_matrix(y_list, pred_list, labels=labels_present)
    p, r, f, sup = precision_recall_fscore_support(
        y_list, pred_list, labels=labels_present, zero_division=0
    )

    per_class = {}
    for i, lbl in enumerate(labels_present):
        per_class[str(lbl)] = {
            "label": label_map.get(int(lbl), str(lbl)),
            "precision": round(float(p[i]), 6),
            "recall": round(float(r[i]), 6),
            "f1": round(float(f[i]), 6),
            "support": int(sup[i]),
        }

    return {
        "model": name,
        "accuracy": round(float(acc), 6),
        "macro_precision": round(float(p_macro), 6),
        "macro_recall": round(float(r_macro), 6),
        "macro_f1": round(float(f_macro), 6),
        "weighted_precision": round(float(p_w), 6),
        "weighted_recall": round(float(r_w), 6),
        "weighted_f1": round(float(f_w), 6),
        "labels": [label_map.get(int(l), str(l)) for l in labels_present],
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "n_samples": int(len(y)),
    }


def get_predictions_with_proba(model, X, classes, label_map):
    """Return (y_pred_list, proba_array) using predict_proba."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
    else:
        raise ValueError("Model lacks predict_proba")
    y_pred_idx = np.argmax(proba, axis=1)
    y_pred = np.array([classes[i] for i in y_pred_idx])
    return y_pred, proba


def train_text_candidate(train, val, test, model_name, use_class_weight, seed=SEED):
    """Fit TF-IDF + classifier on train only; return fitted pipeline + metrics on val/test."""
    X_train = train["norm_text"].astype(str).map(norm_text).tolist()
    y_train = train["label_encoded"].astype(int).tolist()
    X_val = val["norm_text"].astype(str).map(norm_text).tolist()
    y_val = val["label_encoded"].astype(int).tolist()
    X_test = test["norm_text"].astype(str).map(norm_text).tolist()
    y_test = test["label_encoded"].astype(int).tolist()

    vectorizer = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), max_features=5000, lowercase=False,
    )
    Xtr = vectorizer.fit_transform(X_train)  # fit on train only
    Xva = vectorizer.transform(X_val)
    Xte = vectorizer.transform(X_test)

    if model_name == "logistic_regression":
        clf = LogisticRegression(
            max_iter=2000, random_state=seed,
            class_weight="balanced" if use_class_weight else None,
        )
    elif model_name == "linear_svc_calibrated":
        base = LinearSVC(
            max_iter=5000, random_state=seed,
            class_weight="balanced" if use_class_weight else None,
        )
        clf = CalibratedClassifierCV(base, cv=3, method="sigmoid")
    else:
        raise ValueError(f"Unknown model {model_name}")

    clf.fit(Xtr, y_train)

    # val metrics (for selection)
    val_m = evaluate_clf(clf, Xva, y_val, TEXT_LABEL_MAP, f"{model_name}_class_weight_{use_class_weight}_val")
    # test metrics (reported once, not tuned)
    test_m = evaluate_clf(clf, Xte, y_test, TEXT_LABEL_MAP, f"{model_name}_class_weight_{use_class_weight}_test")

    return {
        "model": clf, "vectorizer": vectorizer,
        "val": val_m, "test": test_m,
        "n_features": Xtr.shape[1],
    }


def main():
    print("=" * 70)
    print("PHASE 7.1 — TEXT IMPROVEMENT (candidates only)")
    print("=" * 70)
    print(f"Target: spam recall >= {TARGET_SPAM_RECALL} on test, strong macro F1")
    print(f"Outputs: {CAND}")
    print()

    CAND.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(PREP / "text" / "train" / "text_train.csv")
    val = pd.read_csv(PREP / "text" / "val" / "text_val.csv")
    test = pd.read_csv(PREP / "text" / "test" / "text_test.csv")

    print(f"[TEXT] train={len(train)} val={len(val)} test={len(test)}")
    print(f"[TEXT] train class dist={dict(Counter(train['label']))}")
    print()

    # Candidate grid: 2 model families x 2 class_weight settings = 4 candidates.
    # Selection is done on VALIDATION only.
    candidates = []
    for model_name in ["logistic_regression", "linear_svc_calibrated"]:
        for cw in [False, True]:
            print(f"[TEXT] Training {model_name} class_weight={cw} ...")
            res = train_text_candidate(train, val, test, model_name, cw)
            candidates.append(res)
            print(f"  val_acc={res['val']['accuracy']:.4f} "
                  f"val_macro_f1={res['val']['macro_f1']:.4f} "
                  f"val_spam_recall={res['val']['per_class']['1']['recall']:.4f} "
                  f"val_scam_recall={res['val']['per_class']['3']['recall']:.4f}")

    # --- SELECT ON VALIDATION ONLY ---
    # Priority: (1) spam recall >= 0.80 on val, (2) highest val macro F1.
    # This uses validation data exclusively for selection.
    val_ok = [c for c in candidates
              if c["val"]["per_class"]["1"]["recall"] >= TARGET_SPAM_RECALL]
    pool = val_ok if val_ok else candidates
    best = max(pool, key=lambda c: c["val"]["macro_f1"])

    print()
    print("=" * 70)
    print("VALIDATION SELECTION (no test tuning)")
    print("=" * 70)
    print(f"{'candidate':<55} {'val_acc':>8} {'val_macroF1':>12} {'val_spamR':>10} {'val_scamR':>10}")
    print("-" * 95)
    for c in candidates:
        tag = f"{c['val']['model']}"
        print(f"{tag:<55} {c['val']['accuracy']:>8.4f} {c['val']['macro_f1']:>12.4f} "
              f"{c['val']['per_class']['1']['recall']:>10.4f} {c['val']['per_class']['3']['recall']:>10.4f}")
    print("-" * 95)
    print(f"SELECTED (on val): {best['val']['model']}")
    print(f"  val spam recall={best['val']['per_class']['1']['recall']:.4f} "
          f"(target >= {TARGET_SPAM_RECALL})")
    print()

    # --- TEST (reported once, not tuned) ---
    print("=" * 70)
    print("TEST RESULT (reported once, not tuned)")
    print("=" * 70)
    print(f"model: {best['test']['model']}")
    print(f"  accuracy={best['test']['accuracy']:.4f}")
    print(f"  macro_f1={best['test']['macro_f1']:.4f}  weighted_f1={best['test']['weighted_f1']:.4f}")
    print(f"  spam recall={best['test']['per_class']['1']['recall']:.4f} "
          f"(target >= {TARGET_SPAM_RECALL}) -> "
          f"{'PASS' if best['test']['per_class']['1']['recall'] >= TARGET_SPAM_RECALL else 'FAIL'}")
    print(f"  scam recall={best['test']['per_class']['3']['recall']:.4f}")
    print()
    print(f"  per-class test F1: "
          f"safe={best['test']['per_class']['0']['f1']:.4f} "
          f"spam={best['test']['per_class']['1']['f1']:.4f} "
          f"phishing={best['test']['per_class']['2']['f1']:.4f} "
          f"scam={best['test']['per_class']['3']['f1']:.4f}")
    print()

    # --- Save candidate artifacts ---
    joblib.dump(best["model"], CAND / "text_classifier.pkl")
    joblib.dump(best["vectorizer"], CAND / "text_vectorizer.pkl")
    joblib.dump(TEXT_LABEL_MAP, CAND / "label_map.pkl")

    metadata = {
        "version": "7.1.0-candidate-text",
        "phase": "7.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "phase6_8_prepared",
        "seed": SEED,
        "split": "70/15/15 stratified, random_state=42",
        "note": "CANDIDATE ONLY — production models/ not modified. Approval required before replacing production models.",
        "selection_protocol": "Candidate models fit on train, selected on VALIDATION only. "
                              "Test metrics reported once and not used for selection.",
        "targets": {"spam_recall": TARGET_SPAM_RECALL},
        "text": {
            "algorithm": best["val"]["model"],
            "feature_extraction": "TF-IDF (word, 1-2 grams, max_features=5000)",
            "classes": ["safe", "spam", "phishing", "scam"],
            "label_map": TEXT_LABEL_MAP,
            "n_features": best["n_features"],
            "n_candidates_evaluated": len(candidates),
            "candidates_val": [{k: c["val"][k] for k in ("model", "accuracy", "macro_f1", "per_class")} for c in candidates],
            "selected_model": best["val"]["model"],
            "metrics": {"train": None, "val": best["val"], "test": best["test"]},
        },
        "label_map": TEXT_LABEL_MAP,
        "training_metadata_note": "train metrics omitted to avoid restating; val/test recorded above.",
    }
    # Add train metrics by re-evaluating (cheap, same fitted model)
    # (Kept out of the JSON above for size; record train metrics here.)
    with open(CAND / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)

    print("=" * 70)
    print(f"Candidates saved to: {CAND}")
    print(f"Production models/ NOT touched.")
    print(f"Elapsed: {round(time.time()-T0,1)}s")
    print("=" * 70)
    print("STOPPED — awaiting explicit approval before replacing production models/.")


if __name__ == "__main__":
    main()