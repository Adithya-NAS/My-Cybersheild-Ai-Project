#!/usr/bin/env python3
"""
Quick experiment: RandomForest on URL 23 features to test if non-linear model
can reach macro F1 >= 0.80 while keeping phishing recall >= 0.85.
Uses train/val only (fast), no test tuning. Probabilities computed ONCE.
"""
import sys
import time
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase7_2_train_url import (
    df_xy, URL_LABEL_MAP, PHISHING_LABEL, SAFE_LABEL,
    TARGET_PHISHING_RECALL, TARGET_MACRO_F1,
)

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / "data" / "processed" / "phase6_8_training_ready"

train = pd.read_csv(PREP / "url" / "url_train.csv")
val = pd.read_csv(PREP / "url" / "url_val.csv")

Xtr, ytr = df_xy(train)
Xva, yva = df_xy(val)
yva_list = list(yva)

print(f"train={len(Xtr)} val={len(Xva)} n_features={Xtr.shape[1]}")
print(f"train classes={Counter(ytr)}")

def eval_at_threshold(pos_prob, y_list, thr, label_map, name):
    y_pred = np.where(pos_prob >= thr, PHISHING_LABEL, SAFE_LABEL)
    pred_list = y_pred.tolist()
    acc = accuracy_score(y_list, pred_list)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_list, pred_list, average="macro", zero_division=0)
    labels_present = sorted(set(y_list) | set(pred_list))
    cm = confusion_matrix(y_list, pred_list, labels=labels_present)
    p, r, f, sup = precision_recall_fscore_support(
        y_list, pred_list, labels=labels_present, zero_division=0)
    per_class = {}
    inv_map = {v: k for k, v in label_map.items()}
    for i, lbl in enumerate(labels_present):
        per_class[str(lbl)] = {
            "label": inv_map.get(int(lbl), str(lbl)),
            "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
            "support": int(sup[i]),
        }
    return {
        "accuracy": acc, "macro_f1": f_macro,
        "phish_recall": per_class[str(PHISHING_LABEL)]["recall"],
        "safe_recall": per_class[str(SAFE_LABEL)]["recall"],
        "confusion_matrix": cm.tolist(), "per_class": per_class,
    }

for n_estimators in [200, 400]:
    for cw in [None, "balanced"]:
        print(f"\n=== RandomForest n_estimators={n_estimators} class_weight={cw} ===", flush=True)
        t0 = time.time()
        rf = RandomForestClassifier(
            n_estimators=n_estimators, random_state=42, class_weight=cw,
            n_jobs=-1, max_depth=None, min_samples_leaf=1,
        )
        rf.fit(Xtr, ytr)
        print(f"  fit time: {time.time()-t0:.1f}s", flush=True)

        proba = rf.predict_proba(Xva)
        classes = list(rf.classes_)
        pos_idx = classes.index(PHISHING_LABEL)
        pos_prob = proba[:, pos_idx]

        best = None
        for thr in np.round(np.arange(0.01, 1.00, 0.01), 2):
            m = eval_at_threshold(pos_prob, yva_list, thr, URL_LABEL_MAP, "val")
            if best is None or (m["macro_f1"], m["phish_recall"]) > (best[1]["macro_f1"], best[1]["phish_recall"]):
                best = (thr, m)

        thr, m = best
        print(f"  best thr={thr:.2f} macro_f1={m['macro_f1']:.4f} phish_recall={m['phish_recall']:.4f} "
              f"safe_recall={m['safe_recall']:.4f} acc={m['accuracy']:.4f}", flush=True)
        print(f"  per_class: { {k: round(v['f1'],3) for k,v in m['per_class'].items()} }", flush=True)
        print(f"  targets: phishR>={TARGET_PHISHING_RECALL} {'PASS' if m['phish_recall']>=TARGET_PHISHING_RECALL else 'FAIL'} | "
              f"macroF1>={TARGET_MACRO_F1} {'PASS' if m['macro_f1']>=TARGET_MACRO_F1 else 'FAIL'}", flush=True)
        print(f"  total time: {time.time()-t0:.1f}s", flush=True)
