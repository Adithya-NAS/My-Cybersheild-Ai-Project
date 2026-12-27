#!/usr/bin/env python3
"""
Tradeoff analysis for RandomForest URL model: find thresholds where BOTH
phishing recall >= 0.85 AND macro F1 >= 0.80 hold on VALIDATION.
Uses n_estimators=200 class_weight=balanced (the best so far).
"""
import sys
import time
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_recall_fscore_support, confusion_matrix,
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
test = pd.read_csv(PREP / "url" / "url_test.csv")

Xtr, ytr = df_xy(train)
Xva, yva = df_xy(val)
Xte, yte = df_xy(test)
yva_list = list(yva)
yte_list = list(yte)

TARGET_PHISHING_RECALL = 0.85
TARGET_MACRO_F1 = 0.80

print(f"train={len(Xtr)} val={len(Xva)} test={len(Xte)} n_features={Xtr.shape[1]}")

def eval_at_threshold(pos_prob, y_list, thr, label_map):
    y_pred = np.where(pos_prob >= thr, PHISHING_LABEL, SAFE_LABEL)
    pred_list = y_pred.tolist()
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_list, pred_list, average="macro", zero_division=0)
    p, r, f, sup = precision_recall_fscore_support(
        y_list, pred_list, average=None, zero_division=0)
    labels_present = sorted(set(y_list) | set(pred_list))
    inv_map = {v: k for k, v in label_map.items()}
    per_class = {}
    for i, lbl in enumerate(labels_present):
        per_class[str(lbl)] = {
            "label": inv_map.get(int(lbl), str(lbl)),
            "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
            "support": int(sup[i]),
        }
    return {
        "macro_f1": float(f_macro),
        "phish_recall": per_class[str(PHISHING_LABEL)]["recall"],
        "safe_recall": per_class[str(SAFE_LABEL)]["recall"],
        "per_class": per_class,
    }

# Fit RF once
rf = RandomForestClassifier(
    n_estimators=200, random_state=42, class_weight="balanced",
    n_jobs=-1, max_depth=None, min_samples_leaf=1,
)
t0 = time.time()
rf.fit(Xtr, ytr)
print(f"fit time: {time.time()-t0:.1f}s")

proba_va = rf.predict_proba(Xva)
classes = list(rf.classes_)
pos_idx = classes.index(PHISHING_LABEL)
pos_prob_va = proba_va[:, pos_idx]

print("\nThreshold tradeoff on VALIDATION (macroF1>=0.80 AND phishR>=0.85 both required):")
print(f"{'thr':>5} {'macroF1':>9} {'phishR':>8} {'safeR':>8} {'meets_both':>11}")
best_both = None
for thr in np.round(np.arange(0.01, 1.00, 0.01), 2):
    m = eval_at_threshold(pos_prob_va, yva_list, thr, URL_LABEL_MAP)
    meets = m["macro_f1"] >= TARGET_MACRO_F1 and m["phish_recall"] >= TARGET_PHISHING_RECALL
    if meets:
        if best_both is None or m["macro_f1"] > best_both[1]["macro_f1"]:
            best_both = (thr, m)
    if thr % 0.10 < 0.01:  # print every 0.10
        print(f"{thr:5.2f} {m['macro_f1']:9.4f} {m['phish_recall']:8.4f} {m['safe_recall']:8.4f} {str(meets):>11}")

if best_both:
    thr, m = best_both
    print(f"\nBEST threshold meeting BOTH: thr={thr:.2f} macroF1={m['macro_f1']:.4f} "
          f"phishR={m['phish_recall']:.4f} safeR={m['safe_recall']:.4f}")
else:
    print("\nNO threshold on validation meets BOTH targets.")
    # Show best tradeoff: highest macro_f1 among those meeting phishR>=0.85
    best_phish = None
    for thr in np.round(np.arange(0.01, 1.00, 0.01), 2):
        m = eval_at_threshold(pos_prob_va, yva_list, thr, URL_LABEL_MAP)
        if m["phish_recall"] >= TARGET_PHISHING_RECALL:
            if best_phish is None or m["macro_f1"] > best_phish[1]["macro_f1"]:
                best_phish = (thr, m)
    if best_phish:
        thr, m = best_phish
        print(f"Best macroF1 among phishR>=0.85: thr={thr:.2f} macroF1={m['macro_f1']:.4f} "
              f"phishR={m['phish_recall']:.4f} safeR={m['safe_recall']:.4f}")
    else:
        print("No threshold even meets phishR>=0.85.")
