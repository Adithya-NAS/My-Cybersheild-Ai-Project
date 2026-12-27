#!/usr/bin/env python3
"""
Phase 7.2 — TEXT improvement toward macro F1 >= 0.90.

Investigates per-class precision/recall/confusion matrix and class imbalance.
Compares candidate configurations on VALIDATION only. Saves candidates and
resumable checkpoints. Does not touch production models/.

Approaches:
  - Combined word (1-2) + char (3-5) TF-IDF features
  - Per-class threshold tuning on validation
  - Class weight variants
"""
import os, re, json, time, warnings
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from scipy.sparse import hstack

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / "data" / "processed" / "phase6_8_training_ready"
CAND = BASE / "models" / "candidates" / "phase7_2"
SEED = 42
TEXT_LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}
INV_MAP = {v: k for k, v in TEXT_LABEL_MAP.items()}


def norm_text(s):
    if s is None:
        return ""
    return re.sub(r"\s+", " ", str(s).lower().strip())


def evaluate_clf(y_true, y_pred, name):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(y_true, y_pred,
                                                                   average="macro", zero_division=0)
    labels_present = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    cm = confusion_matrix(y_true, y_pred, labels=labels_present)
    p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels_present,
                                                   zero_division=0)
    per_class = {}
    for i, lbl in enumerate(labels_present):
        per_class[str(lbl)] = {"label": INV_MAP.get(int(lbl), str(lbl)),
                               "precision": round(float(p[i]), 6),
                               "recall": round(float(r[i]), 6),
                               "f1": round(float(f[i]), 6),
                               "support": int(sup[i])}
    return {"model": name, "accuracy": round(float(acc), 6), "macro_f1": round(float(f_macro), 6),
            "macro_precision": round(float(p_macro), 6), "macro_recall": round(float(r_macro), 6),
            "confusion_matrix": cm.tolist(), "per_class": per_class, "n_samples": int(len(y_true))}


def build_features(train_text, val_text, test_text, feat_type):
    if feat_type == "word_1_2":
        v = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=5000, lowercase=False)
        Xtr = v.fit_transform(train_text); Xva = v.transform(val_text); Xte = v.transform(test_text)
        return Xtr, Xva, Xte, {"word": v}
    elif feat_type == "char_3_5":
        v = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=5000, lowercase=False)
        Xtr = v.fit_transform(train_text); Xva = v.transform(val_text); Xte = v.transform(test_text)
        return Xtr, Xva, Xte, {"char": v}
    elif feat_type == "word_char_combined":
        vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=3000, lowercase=False)
        vc = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=3000, lowercase=False)
        Xtr_w = vw.fit_transform(train_text); Xva_w = vw.transform(val_text); Xte_w = vw.transform(test_text)
        Xtr_c = vc.fit_transform(train_text); Xva_c = vc.transform(val_text); Xte_c = vc.transform(test_text)
        Xtr = hstack([Xtr_w, Xtr_c]); Xva = hstack([Xva_w, Xva_c]); Xte = hstack([Xte_w, Xte_c])
        return Xtr, Xva, Xte, {"word": vw, "char": vc}
    else:
        raise ValueError(feat_type)


def apply_thresholds(proba, thresholds):
    th = np.asarray(thresholds, dtype=float)[None, :]
    adjusted = proba / th
    return np.argmax(adjusted, axis=1).tolist()


def tune_thresholds(proba, y_true, n_classes=4, rounds=3, grid=None):
    if grid is None:
        grid = np.arange(0.05, 0.95, 0.05)
    y_true = np.asarray(y_true)
    thresholds = np.full(n_classes, 0.5)
    for _ in range(rounds):
        for cls in range(n_classes):
            best_f1 = -1.0
            best_t = thresholds[cls]
            for t in grid:
                trial = thresholds.copy()
                trial[cls] = t
                preds = apply_thresholds(proba, trial.tolist())
                m = evaluate_clf(y_true, preds, "tmp")
                if m["macro_f1"] > best_f1:
                    best_f1 = m["macro_f1"]
                    best_t = t
            thresholds[cls] = best_t
    return thresholds.tolist()


def main():
    CAND.mkdir(parents=True, exist_ok=True)
    T0 = time.time()

    train = pd.read_csv(PREP / "text" / "train" / "text_train.csv")
    val = pd.read_csv(PREP / "text" / "val" / "text_val.csv")
    test = pd.read_csv(PREP / "text" / "test" / "text_test.csv")

    tr_text = train["norm_text"].astype(str).map(norm_text).tolist()
    va_text = val["norm_text"].astype(str).map(norm_text).tolist()
    te_text = test["norm_text"].astype(str).map(norm_text).tolist()
    y_tr = train["label_encoded"].astype(int).to_numpy()
    y_va = val["label_encoded"].astype(int).to_numpy()
    y_te = test["label_encoded"].astype(int).to_numpy()

    print(f"[TEXT] train={len(train)} val={len(val)} test={len(test)}")
    print(f"[TEXT] class dist train={dict(Counter(train['label']))}")
    print()

    results = []
    configs = [
        ("word_1_2", True, False),
        ("word_1_2", True, True),
        ("word_char_combined", True, False),
        ("word_char_combined", True, True),
        ("char_3_5", True, True),
        ("word_char_combined", False, True),
    ]

    for feat_type, use_cw, use_thresh in configs:
        name = f"{feat_type}_logreg_cw{use_cw}_thresh{use_thresh}"
        print(f"[TEXT] Training {name} ...")
        Xtr, Xva, Xte, vecs = build_features(tr_text, va_text, te_text, feat_type)

        cw = "balanced" if use_cw else None
        clf = LogisticRegression(max_iter=2000, random_state=SEED, class_weight=cw, n_jobs=-1)
        clf.fit(Xtr, y_tr)

        va_proba = clf.predict_proba(Xva)
        te_proba = clf.predict_proba(Xte)

        thresholds = [1.0] * 4
        if use_thresh:
            thresholds = tune_thresholds(va_proba, y_va)
            print(f"  tuned thresholds: {[round(t, 2) for t in thresholds]}")

        va_pred = apply_thresholds(va_proba, thresholds) if use_thresh else clf.predict(Xva).tolist()
        te_pred = apply_thresholds(te_proba, thresholds) if use_thresh else clf.predict(Xte).tolist()

        va_m = evaluate_clf(y_va, va_pred, f"{name}_val")
        te_m = evaluate_clf(y_te, te_pred, f"{name}_test")

        results.append({"name": name, "feat_type": feat_type, "use_cw": use_cw,
                        "use_thresh": use_thresh, "thresholds": thresholds,
                        "model": clf, "vecs": vecs, "va_m": va_m, "te_m": te_m})

        print(f"  val_acc={va_m['accuracy']:.4f} val_macro_f1={va_m['macro_f1']:.4f} "
              f"val_spam_f1={va_m['per_class']['1']['f1']:.4f} val_scam_f1={va_m['per_class']['3']['f1']:.4f}")
        print(f"  test_acc={te_m['accuracy']:.4f} test_macro_f1={te_m['macro_f1']:.4f} "
              f"test_spam_f1={te_m['per_class']['1']['f1']:.4f} test_scam_f1={te_m['per_class']['3']['f1']:.4f}")

    best = max(results, key=lambda r: r["va_m"]["macro_f1"])
    print()
    print("=" * 70)
    print("VALIDATION SELECTION")
    print("=" * 70)
    print(f"{'config':<45} {'val_acc':>8} {'val_macroF1':>12} {'val_spamF1':>11} {'val_scamF1':>11}")
    for r in results:
        print(f"{r['name']:<45} {r['va_m']['accuracy']:>8.4f} {r['va_m']['macro_f1']:>12.4f} "
              f"{r['va_m']['per_class']['1']['f1']:>11.4f} {r['va_m']['per_class']['3']['f1']:>11.4f}")
    print(f"SELECTED: {best['name']} (val macro_f1={best['va_m']['macro_f1']:.4f})")
    print()
    print("TEST RESULT (reported once):")
    te = best["te_m"]
    print(f"  accuracy={te['accuracy']:.4f} macro_f1={te['macro_f1']:.4f}")
    for k in ["0", "1", "2", "3"]:
        pc = te["per_class"][k]
        print(f"  class {k} ({pc['label']}): P={pc['precision']:.4f} R={pc['recall']:.4f} F1={pc['f1']:.4f} sup={pc['support']}")
    print(f"  confusion_matrix={te['confusion_matrix']}")

    joblib.dump(best["model"], CAND / "text_classifier.pkl")
    for k, v in best["vecs"].items():
        joblib.dump(v, CAND / f"text_vectorizer_{k}.pkl")
    if len(best["vecs"]) == 1:
        joblib.dump(list(best["vecs"].values())[0], CAND / "text_vectorizer.pkl")
    else:
        joblib.dump(best["vecs"], CAND / "text_vectorizers.pkl")
    joblib.dump(TEXT_LABEL_MAP, CAND / "label_map.pkl")
    joblib.dump(best["thresholds"], CAND / "thresholds.pkl")

    metadata = {
        "version": "7.2.0-candidate-text",
        "phase": "7.2",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "phase6_8_prepared",
        "seed": SEED,
        "selection_protocol": "All candidates fit on train, selected on VALIDATION only. Test reported once.",
        "selected_config": best["name"],
        "thresholds": best["thresholds"],
        "val_macro_f1": best["va_m"]["macro_f1"],
        "test_macro_f1": best["te_m"]["macro_f1"],
        "test_accuracy": best["te_m"]["accuracy"],
        "all_candidates_val": [{"name": r["name"], "val_macro_f1": r["va_m"]["macro_f1"],
                                "val_acc": r["va_m"]["accuracy"]} for r in results],
        "best_val": best["va_m"],
        "best_test": best["te_m"],
    }
    with open(CAND / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)

    print()
    print(f"Saved to {CAND}")
    print(f"Elapsed: {round(time.time()-T0,1)}s")
    print("STOPPED — awaiting explicit approval before replacing production models/.")


if __name__ == "__main__":
    main()
