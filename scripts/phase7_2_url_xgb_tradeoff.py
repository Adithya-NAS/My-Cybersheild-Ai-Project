#!/usr/bin/env python3
"""
Tradeoff analysis for XGBoost URL model: find thresholds where BOTH
phishing recall >= 0.85 AND macro F1 >= 0.80 hold on VALIDATION.
"""
import sys
import time
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    precision_recall_fscore_support,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase7_2_train_url import (
    df_xy, URL_LABEL_MAP, PHISHING_LABEL, SAFE_LABEL,
)

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / "data" / "processed" / "phase6_8_training_ready"

train = pd.read_csv(PREP / "url" / "url_train.csv")
val = pd.read_csv(PREP / "url" / "url_val.csv")

Xtr, ytr = df_xy(train)
Xva, yva = df_xy(val)
yva_list = list(yva)

# Encode labels to 0/1 for XGBoost
label_to_int = {SAFE_LABEL: 0, PHISHING_LABEL: 1}
ytr_bin = [label_to_int[v] for v in ytr]
yva_bin = [label_to_int[v] for v in yva]

scale_pos_weight = Counter(ytr_bin)[0] / max(Counter(ytr_bin)[1], 1)
print(f"train={len(Xtr)} val={len(Xva)} n_features={Xtr.shape[1]} scale_pos_weight={scale_pos_weight:.2f}")

TARGET_PHISHING_RECALL = 0.85
TARGET_MACRO_F1 = 0.80

def eval_at_threshold(pos_prob, y_list, thr):
    y_pred = np.where(pos_prob >= thr, PHISHING_LABEL, SAFE_LABEL)
    pred_list = y_pred.tolist()
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_list, pred_list, average="macro", zero_division=0)
    p, r, f, sup = precision_recall_fscore_support(
        y_list, pred_list, average=None, zero_division=0, labels=[SAFE_LABEL, PHISHING_LABEL])
    per_class = {}
    inv_map = {0: "safe", 1: "phishing"}
    for i, lbl in enumerate([SAFE_LABEL, PHISHING_LABEL]):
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

configs = [
    {"scale_pos_weight": scale_pos_weight, "max_depth": 6, "n_estimators": 300, "subsample": 0.8, "colsample_bytree": 0.8},
    {"scale_pos_weight": scale_pos_weight * 1.5, "max_depth": 8, "n_estimators": 300, "subsample": 0.8, "colsample_bytree": 0.8},
    {"scale_pos_weight": scale_pos_weight * 0.7, "max_depth": 6, "n_estimators": 300, "subsample": 0.8, "colsample_bytree": 0.8},
]

for cfg in configs:
    t0 = time.time()
    clf = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="auc", random_state=42,
        n_jobs=-1, tree_method="hist", **cfg,
    )
    clf.fit(Xtr, ytr_bin)
    proba_va = clf.predict_proba(Xva)[:, 1]
    print(f"\n=== XGB cfg={cfg} fit={time.time()-t0:.1f}s ===", flush=True)
    best_both = None
    best_phish = None
    for thr in np.round(np.arange(0.01, 1.00, 0.01), 2):
        m = eval_at_threshold(proba_va, yva_list, thr)
        meets = m["macro_f1"] >= TARGET_MACRO_F1 and m["phish_recall"] >= TARGET_PHISHING_RECALL
        if meets and (best_both is None or m["macro_f1"] > best_both[1]["macro_f1"]):
            best_both = (thr, m)
        if m["phish_recall"] >= TARGET_PHISHING_RECALL:
            if best_phish is None or m["macro_f1"] > best_phish[1]["macro_f1"]:
                best_phish = (thr, m)
    if best_both:
        thr, m = best_both
        print(f"  BOTH MEET: thr={thr:.2f} macroF1={m['macro_f1']:.4f} phishR={m['phish_recall']:.4f} safeR={m['safe_recall']:.4f}")
    else:
        print(f"  NO threshold meets BOTH.")
        if best_phish:
            thr, m = best_phish
            print(f"  best macroF1 among phishR>=0.85: thr={thr:.2f} macroF1={m['macro_f1']:.4f} phishR={m['phish_recall']:.4f} safeR={m['safe_recall']:.4f}")
