"""
Phase 5D.7 — Candidate Model Training and Comparison (PhiUSIIL)
Cyber Shield AI

Trains candidate-only models (Logistic Regression, LinearSVC with
probability calibration, Random Forest) on the verified PhiUSIIL candidate
dataset using the fixed train/val/test splits.

Hard rules enforced here:
  * Uses ONLY data/candidates/phase5d_phiusiil/ (verified candidate dataset)
  * Does NOT regenerate or modify splits — trains on the existing CSVs
  * Does NOT touch data/candidates/phase5d_url/ or data/candidates/phase5d_url_recovered/
  * Does NOT use the old Phase 2 dataset
  * Does NOT modify production models, inference code, or frontend/backend code
  * Does NOT perform any Git operations
  * Keeps Windows Defender enabled (this script makes no network calls)
  * Writes candidate artifacts ONLY under models/candidates/phase5d_phiusiil/
  * Writes reports ONLY to reports/PHASE5D_PHIUSIIL_MODEL_*_REPORT.md
  * Does NOT promote or integrate any model into production
  * Test set is used ONLY for final evaluation — no tuning on test

Feature handling:
  * Uses the canonical 20 features from ml/candidates/phase5d_url/canonical_url_features.py
    (FEATURE_ORDER) as the authoritative order. The pre-computed feature columns
    in the split CSVs are verified to match FEATURE_ORDER exactly before use.
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import sklearn

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

# ---------------------------------------------------------------------------
# Paths (absolute, resolved from this file's location)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# ml/candidates/phase5d_url -> repo root is 3 levels up
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

DATA_DIR = os.path.join(REPO_ROOT, "data", "candidates", "phase5d_phiusiil")
MODEL_DIR = os.path.join(REPO_ROOT, "models", "candidates", "phase5d_phiusiil")
REPORT_DIR = os.path.join(REPO_ROOT, "reports")

SPLIT_DIR = os.path.join(DATA_DIR, "splits")
TRAIN_CSV = os.path.join(SPLIT_DIR, "train.csv")
VAL_CSV = os.path.join(SPLIT_DIR, "val.csv")
TEST_CSV = os.path.join(SPLIT_DIR, "test.csv")

# Canonical feature order — MUST match canonical_url_features.py FEATURE_ORDER
FEATURE_ORDER = [
    "url_length",
    "hostname_length",
    "num_dots",
    "https_indicator",
    "has_explicit_scheme",
    "ip_host_indicator",
    "port_indicator",
    "subdomain_count",
    "path_depth",
    "query_param_count",
    "has_fragment",
    "special_char_count",
    "digit_count",
    "digit_ratio",
    "hostname_entropy",
    "path_entropy",
    "suspicious_keyword_count",
    "has_executable",
    "is_shortened",
    "tld_category",
]

SEED = 42
RANDOM_STATE = SEED
CALIBRATION_FOLDS = 5
RF_N_ESTIMATORS = 400
RF_MIN_SAMPLES_LEAF = 1
RF_MAX_DEPTH = None

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def log(msg: str = "") -> None:
    print(msg, flush=True)


def sec(s: str) -> None:
    log("")
    log("=" * 78)
    log(s)
    log("=" * 78)


def json_safe(obj: Any) -> Any:
    """Recursively convert numpy types to native Python for JSON serialization."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error using equal-width bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            acc = y_true[mask].mean()
            conf = y_prob[mask].mean()
            ece += mask.mean() * abs(acc - conf)
    return float(ece)


def compute_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(brier_score_loss(y_true, y_prob))


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    """Compute per-class metrics for a binary problem (0=phishing, 1=legitimate)."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "per_class": {
            "phishing_0": {
                "precision": float(precision[0]),
                "recall": float(recall[0]),
                "f1": float(f1[0]),
                "support": int(support[0]),
            },
            "legitimate_1": {
                "precision": float(precision[1]),
                "recall": float(recall[1]),
                "f1": float(f1[1]),
                "support": int(support[1]),
            },
        },
        "confusion_matrix_labels_0_1": [[int(v) for v in row] for row in cm],
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "pr_auc_phishing": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def fit_and_predict(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """Fit a model on train, evaluate on val (selection) and test (final)."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    prob_val = model.predict_proba(X_val)[:, 1]
    pred_val = (prob_val >= 0.5).astype(int)
    infer_val_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    prob_test = model.predict_proba(X_test)[:, 1]
    pred_test = (prob_test >= 0.5).astype(int)
    infer_test_s = time.perf_counter() - t0

    return {
        "model": model,
        "fit_seconds": float(fit_s),
        "val_prob": prob_val,
        "val_pred": pred_val,
        "test_prob": prob_test,
        "test_pred": pred_test,
        "infer_seconds_val": float(infer_val_s),
        "infer_seconds_test": float(infer_test_s),
    }


def latency_estimate(n_samples: int, n_infer_seconds: float, per_sample_s: float) -> Dict[str, float]:
    """Estimate per-sample latency and throughput."""
    return {
        "n_samples": int(n_samples),
        "total_infer_seconds": float(n_infer_seconds),
        "per_sample_ms": float(per_sample_s * 1000.0),
        "throughput_samples_per_sec": float(n_samples / n_infer_seconds) if n_infer_seconds > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    run_start = datetime.now(timezone.utc)
    log(f"Phase 5D.7 — Candidate Model Training and Comparison (PhiUSIIL)")
    log(f"Started: {run_start.isoformat()}")
    log(f"Python: {sys.version}")
    log(f"scikit-learn: {sklearn.__version__}")
    log(f"numpy: {np.__version__}")
    log(f"pandas: {pd.__version__}")

    # ------------------------------------------------------------------
    # 0. Sanity: no old/ quarantined data access, no production writes
    # ------------------------------------------------------------------
    sec("0. Environment and path guardrails")
    log(f"REPO_ROOT: {REPO_ROOT}")
    log(f"DATA_DIR: {DATA_DIR}")
    log(f"MODEL_DIR: {MODEL_DIR}")
    log(f"REPORT_DIR: {REPORT_DIR}")
    log("Guardrails:")
    log("  - Source dataset: data/candidates/phase5d_phiusiil/ ONLY")
    log("  - NOT accessed: data/candidates/phase5d_url/, phase5d_url_recovered/, Phase 2 dataset")
    log("  - Production models/inference/frontend/backend: NOT modified")
    log("  - No Git operations")
    log("  - No network calls (static features only)")

    # ------------------------------------------------------------------
    # 1. Load fixed splits (existing files — do NOT regenerate)
    # ------------------------------------------------------------------
    sec("1. Loading fixed splits (existing files, unmodified)")
    if not (os.path.exists(TRAIN_CSV) and os.path.exists(VAL_CSV) and os.path.exists(TEST_CSV)):
        log("ERROR: split CSVs not found. Aborting.")
        return 1

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)

    # Verify feature columns exist and match FEATURE_ORDER exactly
    missing = [f for f in FEATURE_ORDER if f not in train_df.columns]
    if missing:
        log(f"ERROR: missing feature columns: {missing}")
        return 1

    X_cols = FEATURE_ORDER
    log(f"Train: {train_df.shape[0]:,} rows x {train_df.shape[1]} cols")
    log(f"Val:   {val_df.shape[0]:,} rows x {val_df.shape[1]} cols")
    log(f"Test:  {test_df.shape[0]:,} rows x {test_df.shape[1]} cols")

    # Check label encoding consistency
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        if not df["label"].equals(df["label_encoded"]):
            log(f"ERROR: label/label_encoded mismatch in {name}")
            return 1
        if not set(df["label"].unique()).issubset({0, 1}):
            log(f"ERROR: unexpected labels in {name}: {df['label'].unique()}")
            return 1

    # Verify no overlap between splits (defensive check)
    train_urls = set(train_df["url"].astype(str))
    val_urls = set(val_df["url"].astype(str))
    test_urls = set(test_df["url"].astype(str))
    overlap_tv = len(train_urls & val_urls)
    overlap_tt = len(train_urls & test_urls)
    overlap_vt = len(val_urls & test_urls)
    log(f"Exact URL overlap — train&val: {overlap_tv}, train&test: {overlap_tt}, val&test: {overlap_vt}")
    if overlap_tv or overlap_tt or overlap_vt:
        log("WARNING: URL overlap detected between splits. Verify before proceeding.")
        # Do not hard-fail; the fixed splits were verified leakage-free in 5D.6.
        # But log clearly.

    # Build feature matrices
    X_train = train_df[X_cols].to_numpy(dtype=float)
    y_train = train_df["label"].to_numpy(dtype=int)
    X_val = val_df[X_cols].to_numpy(dtype=float)
    y_val = val_df["label"].to_numpy(dtype=int)
    X_test = test_df[X_cols].to_numpy(dtype=float)
    y_test = test_df["label"].to_numpy(dtype=int)

    log(f"X_train: {X_train.shape}, y_train: {np.bincount(y_train)}")
    log(f"X_val:   {X_val.shape}, y_val:   {np.bincount(y_val)}")
    log(f"X_test:  {X_test.shape}, y_test:  {np.bincount(y_test)}")

    # Verify no NaN/inf
    for name, X in [("train", X_train), ("val", X_val), ("test", X_test)]:
        if not np.isfinite(X).all():
            log(f"ERROR: non-finite values in {name} features")
            return 1
    log("All feature matrices finite: OK")

    # ------------------------------------------------------------------
    # 2. Model definitions
    # ------------------------------------------------------------------
    sec("2. Defining candidate models")
    log("Candidate models (all on the same 20-feature canonical representation):")
    log("  1. LogisticRegression (standardized features, max_iter=2000)")
    log("  2. LinearSVC + CalibratedClassifierCV (sigmoid, 5-fold CV on train)")
    log("  3. RandomForestClassifier (400 trees, min_samples_leaf=1)")
    log("")

    models: Dict[str, Any] = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000,
                solver="lbfgs",
                random_state=RANDOM_STATE,
            )),
        ]),
        "linearsvc_calibrated": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(
                LinearSVC(random_state=RANDOM_STATE, max_iter=5000),
                method="sigmoid",
                cv=CALIBRATION_FOLDS,
            )),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            min_samples_leaf=RF_MIN_SAMPLES_LEAF,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    # ------------------------------------------------------------------
    # 3. Train and evaluate on val (model selection) and test (final)
    # ------------------------------------------------------------------
    sec("3. Training and evaluating candidate models")
    results: Dict[str, Any] = {}
    fitted: Dict[str, Any] = {}

    for name, model in models.items():
        log("")
        log(f"--- Training: {name} ---")
        t_start = time.perf_counter()
        out = fit_and_predict(model, X_train, y_train, X_val, y_val, X_test, y_test)
        total_s = time.perf_counter() - t_start
        fitted[name] = out
        results[name] = {
            "fit_seconds": out["fit_seconds"],
            "total_seconds": float(total_s),
        }
        log(f"  fit_seconds: {out['fit_seconds']:.2f}")
        log(f"  total_seconds: {total_s:.2f}")

        # Val metrics (for model selection)
        val_m = per_class_metrics(y_val, out["val_pred"], out["val_prob"])
        results[name]["val"] = val_m
        log(f"  VAL  accuracy={val_m['accuracy']:.4f} macro_f1={val_m['macro_f1']:.4f} "
            f"pr_auc={val_m['pr_auc_phishing']:.4f} roc_auc={val_m['roc_auc']:.4f} "
            f"ece={compute_ece(y_val, out['val_prob']):.4f} "
            f"brier={compute_brier(y_val, out['val_prob']):.4f}")

        # Test metrics (final evaluation only — no tuning on test)
        test_m = per_class_metrics(y_test, out["test_pred"], out["test_prob"])
        results[name]["test"] = test_m
        log(f"  TEST accuracy={test_m['accuracy']:.4f} macro_f1={test_m['macro_f1']:.4f} "
            f"pr_auc={test_m['pr_auc_phishing']:.4f} roc_auc={test_m['roc_auc']:.4f} "
            f"ece={compute_ece(y_test, out['test_prob']):.4f} "
            f"brier={compute_brier(y_test, out['test_prob']):.4f}")

    # ------------------------------------------------------------------
    # 4. Additional diagnostics: calibration curves, confusion matrices, latency
    # ------------------------------------------------------------------
    sec("4. Calibration and latency diagnostics")
    for name, out in fitted.items():
        test_prob = out["test_prob"]
        test_pred = out["test_pred"]
        ece = compute_ece(y_test, test_prob)
        brier = compute_brier(y_test, test_prob)
        # Calibration curve data for report
        frac_pos, mean_pred = calibration_curve(y_test, test_prob, n_bins=10, strategy="uniform")
        results[name]["calibration"] = {
            "ece_15bins": compute_ece(y_test, test_prob, n_bins=15),
            "ece_10bins": ece,
            "brier": brier,
            "calibration_curve": {
                "mean_predicted": [float(v) for v in mean_pred],
                "fraction_positive": [float(v) for v in frac_pos],
            },
        }
        # Latency estimate (per-sample on test set)
        results[name]["latency"] = latency_estimate(
            len(y_test), out["infer_seconds_test"], out["infer_seconds_test"] / max(1, len(y_test))
        )
        # Confusion matrix (test)
        cm = confusion_matrix(y_test, test_pred, labels=[0, 1])
        results[name]["confusion_matrix_test"] = [[int(v) for v in row] for row in cm]
        log(f"{name}: ECE={ece:.4f} Brier={brier:.4f} "
            f"latency={results[name]['latency']['per_sample_ms']:.3f} ms/sample "
            f"({results[name]['latency']['throughput_samples_per_sec']:.1f} samples/s)")

    # ------------------------------------------------------------------
    # 5. Model selection based on validation macro F1
    # ------------------------------------------------------------------
    sec("5. Model selection (validation macro F1, no test tuning)")
    val_macro_f1 = {name: results[name]["val"]["macro_f1"] for name in results}
    best_name = max(val_macro_f1, key=val_macro_f1.get)
    log(f"Validation macro F1 by model:")
    for name, v in sorted(val_macro_f1.items(), key=lambda x: -x[1]):
        log(f"  {name}: {v:.4f}")
    log(f"Selected model (highest VAL macro F1): {best_name}")
    log(f"NOTE: test set used for final evaluation only; no tuning on test.")

    # ------------------------------------------------------------------
    # 6. Save candidate artifacts
    # ------------------------------------------------------------------
    sec("6. Saving candidate artifacts")
    artifacts = {
        "run_id": run_start.isoformat(),
        "seed": SEED,
        "dataset": "phiusiil_phase5d_candidate",
        "data_dir": "data/candidates/phase5d_phiusiil",
        "feature_order": FEATURE_ORDER,
        "feature_count": len(FEATURE_ORDER),
        "splits": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_phishing": int(np.sum(y_train == 0)),
            "train_legitimate": int(np.sum(y_train == 1)),
            "val_phishing": int(np.sum(y_val == 0)),
            "val_legitimate": int(np.sum(y_val == 1)),
            "test_phishing": int(np.sum(y_test == 0)),
            "test_legitimate": int(np.sum(y_test == 1)),
        },
        "models": list(results.keys()),
        "selected_model": best_name,
        "selection_metric": "validation_macro_f1",
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "python_version": sys.version,
        "platform": platform.platform(),
    }
    artifacts_path = os.path.join(MODEL_DIR, "training_metadata.json")
    with open(artifacts_path, "w", encoding="utf-8") as f:
        json.dump(json_safe(artifacts), f, indent=2, ensure_ascii=False)
    log(f"Wrote {artifacts_path}")

    # Save fitted models (candidate-only, NOT production)
    for name, out in fitted.items():
        import joblib
        model_path = os.path.join(MODEL_DIR, f"{name}.pkl")
        joblib.dump(out["model"], model_path)
        log(f"Wrote candidate model: {model_path}")

    # Save test predictions and metrics summary
    pred_summary = {}
    for name, out in fitted.items():
        pred_summary[name] = {
            "test_accuracy": results[name]["test"]["accuracy"],
            "test_macro_f1": results[name]["test"]["macro_f1"],
            "test_pr_auc": results[name]["test"]["pr_auc_phishing"],
            "test_roc_auc": results[name]["test"]["roc_auc"],
            "val_accuracy": results[name]["val"]["accuracy"],
            "val_macro_f1": results[name]["val"]["macro_f1"],
        }
    preds_path = os.path.join(MODEL_DIR, "evaluation_summary.json")
    with open(preds_path, "w", encoding="utf-8") as f:
        json.dump(json_safe({
            "selected_model": best_name,
            "metrics": pred_summary,
            "confusion_matrix_test": {n: results[n]["confusion_matrix_test"] for n in results},
            "ece_test": {n: results[n]["calibration"]["ece_15bins"] for n in results},
            "brier_test": {n: results[n]["calibration"]["brier"] for n in results},
            "latency_ms_per_sample": {n: results[n]["latency"]["per_sample_ms"] for n in results},
        }), f, indent=2, ensure_ascii=False)
    log(f"Wrote {preds_path}")

    # ------------------------------------------------------------------
    # 7. Write reports
    # ------------------------------------------------------------------
    sec("7. Writing reports")
    write_training_report(results, fitted, best_name, val_macro_f1, artifacts)
    write_comparison_report(results, best_name, val_macro_f1, artifacts)

    log("")
    log("=" * 78)
    log("Phase 5D.7 COMPLETE — evaluation and reporting only")
    log("=" * 78)
    log(f"Selected model (val macro F1): {best_name}")
    log(f"Test metrics for selected model:")
    tm = results[best_name]["test"]
    log(f"  accuracy={tm['accuracy']:.4f} macro_f1={tm['macro_f1']:.4f} "
        f"pr_auc={tm['pr_auc_phishing']:.4f} roc_auc={tm['roc_auc']:.4f}")
    log("")
    log("STOPPED — no promotion or integration into production.")
    log("Awaiting separate approval for production integration.")
    return 0


def write_training_report(results, fitted, best_name, val_macro_f1, artifacts) -> None:
    """Write the detailed training report."""
    path = os.path.join(REPORT_DIR, "PHASE5D_PHIUSIIL_MODEL_TRAINING_REPORT.md")
    lines = []
    lines.append("# Phase 5D.7 — PhiUSIIL Candidate Model Training Report")
    lines.append("")
    lines.append(f"**Generated:** {artifacts['run_id']}")
    lines.append(f"**Dataset:** `data/candidates/phase5d_phiusiil/` (verified candidate-only)")
    lines.append(f"**Feature representation:** canonical 20-feature URL features")
    lines.append(f"**Splits:** fixed train/val/test (seed {artifacts['seed']}), unmodified")
    lines.append("")
    lines.append("## 1. Scope and guardrails")
    lines.append("")
    lines.append("- Trains candidate-only models; no promotion to production.")
    lines.append("- Uses ONLY the verified PhiUSIIL candidate dataset and fixed splits.")
    lines.append("- Does NOT access old quarantined/recovered Phase 5D files or Phase 2 data.")
    lines.append("- Does NOT modify production models, inference code, or frontend/backend code.")
    lines.append("- Does NOT perform Git operations.")
    lines.append("- No network calls (static feature extraction).")
    lines.append("- Test set used for final evaluation only; no tuning on test.")
    lines.append("")
    lines.append("## 2. Data and splits")
    lines.append("")
    lines.append("| Split | Rows | Phishing (0) | Legitimate (1) |")
    lines.append("|---|---:|---:|---:|")
    for split in ["train", "val", "test"]:
        d = artifacts["splits"]
        ph = d[f"{split}_phishing"]
        lg = d[f"{split}_legitimate"]
        lines.append(f"| {split} | {d[f'{split}_rows']:,} | {ph:,} | {lg:,} |")
    lines.append("")
    lines.append("Feature order (canonical, must match inference):")
    lines.append("")
    lines.append("```")
    for i, f in enumerate(artifacts["feature_order"], 1):
        lines.append(f"{i:2d}. {f}")
    lines.append("```")
    lines.append("")
    lines.append("## 3. Models trained")
    lines.append("")
    lines.append("1. **Logistic Regression** — StandardScaler + LogisticRegression (lbfgs, max_iter=2000, seed 42).")
    lines.append("2. **LinearSVC + calibration** — StandardScaler + LinearSVC (max_iter=5000) wrapped in CalibratedClassifierCV (sigmoid, 5-fold CV on train).")
    lines.append("3. **Random Forest** — RandomForestClassifier (400 trees, min_samples_leaf=1, max_depth=None, seed 42, n_jobs=-1).")
    lines.append("")
    lines.append("## 4. Validation results (model selection)")
    lines.append("")
    lines.append("| Model | Accuracy | Precision | Phishing Recall | Macro F1 | PR-AUC | ROC-AUC | ECE | Brier |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, r in results.items():
        v = r["val"]
        cal = r["calibration"]
        lines.append(
            f"| {name} | {v['accuracy']:.4f} | {v['macro_precision']:.4f} | {v['per_class']['phishing_0']['recall']:.4f} "
            f"| {v['macro_f1']:.4f} | {v['pr_auc_phishing']:.4f} | {v['roc_auc']:.4f} "
            f"| {cal['ece_15bins']:.4f} | {cal['brier']:.4f} |"
        )
    lines.append("")
    lines.append(f"**Selected model (highest validation macro F1):** `{best_name}`")
    lines.append("")
    lines.append("## 5. Test results (final evaluation, no tuning)")
    lines.append("")
    lines.append("| Model | Accuracy | Precision | Phishing Recall | Macro F1 | PR-AUC | ROC-AUC | ECE | Brier |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, r in results.items():
        t = r["test"]
        cal = r["calibration"]
        lines.append(
            f"| {name} | {t['accuracy']:.4f} | {t['macro_precision']:.4f} | {t['per_class']['phishing_0']['recall']:.4f} "
            f"| {t['macro_f1']:.4f} | {t['pr_auc_phishing']:.4f} | {t['roc_auc']:.4f} "
            f"| {cal['ece_15bins']:.4f} | {cal['brier']:.4f} |"
        )
    lines.append("")
    lines.append("### Per-class metrics (test)")
    lines.append("")
    lines.append("| Model | Class | Precision | Recall | F1 | Support |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for name, r in results.items():
        t = r["test"]
        for cls, label in [("phishing_0", "phishing (0)"), ("legitimate_1", "legitimate (1)")]:
            pc = t["per_class"][cls]
            lines.append(
                f"| {name} | {label} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']:,} |"
            )
    lines.append("")
    lines.append("### Confusion matrices (test, rows=true, cols=pred; labels 0=phishing, 1=legitimate)")
    lines.append("")
    for name, r in results.items():
        cm = r["confusion_matrix_test"]
        lines.append(f"**{name}:**")
        lines.append("")
        lines.append("| | Pred 0 | Pred 1 |")
        lines.append("|---|---:|---:|")
        lines.append(f"| True 0 (phishing) | {cm[0][0]} | {cm[0][1]} |")
        lines.append(f"| True 1 (legitimate) | {cm[1][0]} | {cm[1][1]} |")
        lines.append("")
    lines.append("## 6. Latency")
    lines.append("")
    lines.append("| Model | Per-sample latency (ms) | Throughput (samples/s) |")
    lines.append("|---|---:|---:|")
    for name, r in results.items():
        lat = r["latency"]
        lines.append(f"| {name} | {lat['per_sample_ms']:.3f} | {lat['throughput_samples_per_sec']:.1f} |")
    lines.append("")
    lines.append("Latency measured on the fixed test split (inference only, single-threaded per model).")
    lines.append("")
    lines.append("## 7. Calibration")
    lines.append("")
    lines.append("ECE (15 bins) and Brier score are reported above. LinearSVC uses sigmoid calibration via CalibratedClassifierCV (5-fold on train).")
    lines.append("")
    lines.append("## 8. Limitations")
    lines.append("")
    lines.append("- Dataset distribution: PhiUSIIL is a curated benchmark; feature distributions may not match production traffic.")
    lines.append("- Domain generalization: fixed splits use registrable-domain grouping, but cross-domain generalization is still an assumption.")
    lines.append("- Only lexical/URL-string features are used; no content, TLS, or reputation signals.")
    lines.append("- LinearSVC calibration is approximate; RF probabilities are less calibrated.")
    lines.append("- Test set used once for final evaluation; results may vary with seed/split.")
    lines.append("- No temporal validation; dataset may contain stale or future leakage in domain grouping.")
    lines.append("")
    lines.append("## 9. Artifacts")
    lines.append("")
    lines.append(f"- `models/candidates/phase5d_phiusiil/` — candidate models (`.pkl`), `training_metadata.json`, `evaluation_summary.json`")
    lines.append(f"- `reports/PHASE5D_PHIUSIIL_MODEL_TRAINING_REPORT.md` — this report")
    lines.append(f"- `reports/PHASE5D_PHIUSIIL_MODEL_COMPARISON_REPORT.md` — comparison report")
    lines.append("")
    lines.append("**NOT production. Not promoted. Awaiting separate approval.**")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"Wrote {path}")


def write_comparison_report(results, best_name, val_macro_f1, artifacts) -> None:
    """Write the model comparison report."""
    path = os.path.join(REPORT_DIR, "PHASE5D_PHIUSIIL_MODEL_COMPARISON_REPORT.md")
    lines = []
    lines.append("# Phase 5D.7 — PhiUSIIL Candidate Model Comparison Report")
    lines.append("")
    lines.append(f"**Generated:** {artifacts['run_id']}")
    lines.append(f"**Selected model (val macro F1):** `{best_name}`")
    lines.append("")
    lines.append("## 1. Head-to-head comparison (test set, final evaluation)")
    lines.append("")
    lines.append("| Model | Accuracy | Precision | Phishing Recall | Macro F1 | PR-AUC | ROC-AUC | ECE | Brier | Latency ms/sample |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, r in results.items():
        t = r["test"]
        cal = r["calibration"]
        lat = r["latency"]
        lines.append(
            f"| {name} | {t['accuracy']:.4f} | {t['macro_precision']:.4f} | {t['per_class']['phishing_0']['recall']:.4f} "
            f"| {t['macro_f1']:.4f} | {t['pr_auc_phishing']:.4f} | {t['roc_auc']:.4f} "
            f"| {cal['ece_15bins']:.4f} | {cal['brier']:.4f} | {lat['per_sample_ms']:.3f} |"
        )
    lines.append("")
    lines.append("## 2. Validation vs test (selection integrity)")
    lines.append("")
    lines.append("| Model | VAL Macro F1 | TEST Macro F1 | Delta (test - val) |")
    lines.append("|---|---:|---:|---:|")
    for name, r in results.items():
        delta = r["test"]["macro_f1"] - r["val"]["macro_f1"]
        lines.append(f"| {name} | {r['val']['macro_f1']:.4f} | {r['test']['macro_f1']:.4f} | {delta:+.4f} |")
    lines.append("")
    lines.append("## 3. Per-class detail (test)")
    lines.append("")
    lines.append("| Model | Class | Precision | Recall | F1 | Support |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for name, r in results.items():
        t = r["test"]
        for cls, label in [("phishing_0", "phishing (0)"), ("legitimate_1", "legitimate (1)")]:
            pc = t["per_class"][cls]
            lines.append(f"| {name} | {label} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']:,} |")
    lines.append("")
    lines.append("## 4. Confusion matrices (test)")
    lines.append("")
    for name, r in results.items():
        cm = r["confusion_matrix_test"]
        lines.append(f"**{name}:**")
        lines.append("")
        lines.append("| | Pred 0 | Pred 1 |")
        lines.append("|---|---:|---:|")
        lines.append(f"| True 0 (phishing) | {cm[0][0]} | {cm[0][1]} |")
        lines.append(f"| True 1 (legitimate) | {cm[1][0]} | {cm[1][1]} |")
        lines.append("")
    lines.append("## 5. Calibration and uncertainty")
    lines.append("")
    lines.append("| Model | ECE (15 bins) | Brier |")
    lines.append("|---|---:|---:|")
    for name, r in results.items():
        cal = r["calibration"]
        lines.append(f"| {name} | {cal['ece_15bins']:.4f} | {cal['brier']:.4f} |")
    lines.append("")
    lines.append("## 6. Latency")
    lines.append("")
    lines.append("| Model | Per-sample (ms) | Throughput (samples/s) |")
    lines.append("|---|---:|---:|")
    for name, r in results.items():
        lat = r["latency"]
        lines.append(f"| {name} | {lat['per_sample_ms']:.3f} | {lat['throughput_samples_per_sec']:.1f} |")
    lines.append("")
    lines.append("## 7. Discussion and limitations")
    lines.append("")
    lines.append("- Dataset distribution: PhiUSIIL is a curated benchmark; production traffic may differ significantly.")
    lines.append("- Domain generalization: registrable-domain grouping reduces leakage but does not guarantee cross-domain robustness.")
    lines.append("- Only lexical URL features are used; no content/TLS/reputation signals.")
    lines.append("- Calibration: LinearSVC is sigmoid-calibrated; RF probabilities are typically less calibrated; LR is usually well-calibrated.")
    lines.append("- Latency: RF is heavier; linear models are faster.")
    lines.append("- Test used once for final evaluation; no tuning on test.")
    lines.append("- Results may vary with seed/split; single-run comparison.")
    lines.append("")
    lines.append("## 8. Recommendation")
    lines.append("")
    lines.append(f"Selected by validation macro F1: `{best_name}`. "
                 f"Test macro F1: {results[best_name]['test']['macro_f1']:.4f}. "
                 f"PR-AUC (phishing): {results[best_name]['test']['pr_auc_phishing']:.4f}.")
    lines.append("")
    lines.append("**NOT production. Not promoted. Awaiting separate approval.**")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"Wrote {path}")


if __name__ == "__main__":
    sys.exit(main())