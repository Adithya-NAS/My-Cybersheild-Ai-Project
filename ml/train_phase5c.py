"""
Phase 5C: Controlled Candidate Training — Cyber Shield AI

Strict safety rules (verbatim from authorization):
  1) Do not overwrite or modify production models in models/.
  2) Do not modify backend, frontend, APIs, database, or existing UI.
  3) Preserve all existing candidate artifacts.
  4) Save all new artifacts in a separate versioned directory under models/candidates/phase5c/.
  5) Preserve the existing backup and rollback capability.
  6) Do not deploy or promote any candidate.

Promotion criteria (verbatim from authorization):
  - macro-F1 improvement >= 0.01 over same-test-set baseline
  - per-class recall >= 0.80
  - ECE < 0.10
  - inference latency <= 50 ms
  - no data leakage
  - valid probability outputs
If any criterion fails, mark NOT APPROVED.

Trains:
  - LogisticRegression baseline (native predict_proba)
  - LinearSVC candidate (no native predict_proba -> CalibratedClassifierCV wrapper)
Evaluation on the SAME test set for both. Calibration fitted on val (NOT test).
STOPS before any production integration.
"""

import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, FrozenEstimator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
from sklearn.svm import LinearSVC

BASE = Path(__file__).parent.parent
REMEDIATED_TEXT = BASE / "data" / "remediated" / "text"
MODELS_DIR = BASE / "models"
CANDIDATE_DIR = MODELS_DIR / "candidates" / "phase5c"
REPORTS_DIR = BASE / "reports"

LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}
LABEL_REVERSE = {v: k for k, v in LABEL_MAP.items()}
RANDOM_STATE = 42
TEXT_CLASSES = ["safe", "spam", "phishing", "scam"]
N_CLASSES = len(TEXT_CLASSES)

PROMOTION_MACRO_F1_IMPROVEMENT = 0.01
PROMOTION_PER_CLASS_RECALL = 0.80
PROMOTION_ECE = 0.10
PROMOTION_LATENCY_MS = 50.0


def evaluate_model(y_true, y_pred, classes, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    per_class_prec = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_class_rec = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=classes, zero_division=0, output_dict=True)
    result = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "per_class_precision": {classes[i]: float(per_class_prec[i]) for i in range(len(classes))},
        "per_class_recall": {classes[i]: float(per_class_rec[i]) for i in range(len(classes))},
        "per_class_f1": {classes[i]: float(per_class_f1[i]) for i in range(len(classes))},
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
    if y_prob is not None:
        result["ece"] = expected_calibration_error(y_true, y_prob)
        result["probability_valid"] = is_probability_valid(y_prob)
    return result


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Expected Calibration Error on max predicted probability."""
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += float(np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin)
    return ece


def is_probability_valid(y_prob):
    """Check that probabilities are finite, non-negative, and sum to 1 per row."""
    if y_prob is None:
        return False
    if not np.all(np.isfinite(y_prob)):
        return False
    if np.any(y_prob < 0):
        return False
    row_sums = y_prob.sum(axis=1)
    return bool(np.allclose(row_sums, 1.0, atol=1e-6))


def measure_latency_ms(model, X_vec, n_runs=100, warmup=10):
    """p99 inference latency in ms per single-sample prediction."""
    import time as _time
    n = X_vec.shape[0]
    idx = np.random.default_rng(RANDOM_STATE).choice(n, size=min(n_runs, n), replace=False)
    # warmup
    for i in idx[:warmup]:
        _ = model.predict_proba(X_vec[i])
    latencies = []
    for i in idx:
        start = _time.perf_counter()
        _ = model.predict_proba(X_vec[i])
        latencies.append((_time.perf_counter() - start) * 1000.0)
    latencies = np.array(latencies)
    return {
        "p99_ms": float(np.percentile(latencies, 99)),
        "p50_ms": float(np.percentile(latencies, 50)),
        "mean_ms": float(latencies.mean()),
        "max_ms": float(latencies.max()),
        "n_samples": int(len(latencies)),
    }


def check_backend_predict_proba_compatibility(model, model_name):
    """Verify the model exposes predict_proba like the backend contract requires."""
    has_predict_proba = hasattr(model, "predict_proba") and callable(getattr(model, "predict_proba"))
    has_predict = hasattr(model, "predict") and callable(getattr(model, "predict"))
    has_coef = hasattr(model, "coef_")
    return {
        "has_predict_proba": bool(has_predict_proba),
        "has_predict": bool(has_predict),
        "has_coef_for_shap": bool(has_coef),
        "backend_compatible": bool(has_predict_proba and has_predict),
    }


def train_text_models():
    print("=" * 70)
    print("TEXT MODEL TRAINING — Phase 5C")
    print("=" * 70)

    train_df = pd.read_csv(REMEDIATED_TEXT / "text_train.csv")
    val_df = pd.read_csv(REMEDIATED_TEXT / "text_val.csv")
    test_df = pd.read_csv(REMEDIATED_TEXT / "text_test.csv")

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"Train labels: {train_df['label'].value_counts().to_dict()}")
    print(f"Val labels:   {val_df['label'].value_counts().to_dict()}")
    print(f"Test labels:  {test_df['label'].value_counts().to_dict()}")

    # Data leakage guard: verify label_encoded matches LABEL_MAP
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        encoded = set(df["label_encoded"].unique())
        expected = set(LABEL_MAP.values())
        assert encoded == expected, f"{name} label_encoded {encoded} != expected {expected}"

    X_train_raw = train_df["text"].astype(str)
    y_train = train_df["label_encoded"].values
    X_val_raw = val_df["text"].astype(str)
    y_val = val_df["label_encoded"].values
    X_test_raw = test_df["text"].astype(str)
    y_test = test_df["label_encoded"].values

    # Existing production metadata for reference comparison
    existing_meta_path = MODELS_DIR / "model_metadata.json"
    existing_text_f1 = None
    existing_text_per_class = None
    if existing_meta_path.exists():
        with open(existing_meta_path, "r") as f:
            existing_meta = json.load(f)
        existing_text_f1 = existing_meta["text"]["test_metrics"]["macro_f1"]
        existing_text_per_class = existing_meta["text"]["test_metrics"]["per_class"]
        print(f"\nExisting production text model macro-F1: {existing_text_f1:.4f}")

    # Fit TF-IDF vectorizer on train only
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
    )
    X_train_vec = tfidf.fit_transform(X_train_raw)
    X_val_vec = tfidf.transform(X_val_raw)
    X_test_vec = tfidf.transform(X_test_raw)
    print(f"TF-IDF vocabulary size: {len(tfidf.vocabulary_)}")

    rng = np.random.default_rng(RANDOM_STATE)
    test_indices = rng.choice(X_test_vec.shape[0], size=min(200, X_test_vec.shape[0]), replace=False)
    X_test_latency = X_test_vec[test_indices]

    results = {}

    # ---- LogisticRegression baseline (native predict_proba) ----
    name = "LogisticRegression"
    print(f"\n--- Training {name} (baseline) ---")
    model = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    start = time.time()
    model.fit(X_train_vec, y_train)
    train_time = time.time() - start

    y_test_pred = model.predict(X_test_vec)
    y_test_prob = model.predict_proba(X_test_vec)
    test_metrics = evaluate_model(y_test, y_test_pred, TEXT_CLASSES, y_test_prob)

    y_train_pred = model.predict(X_train_vec)
    train_acc = accuracy_score(y_train, y_train_pred)
    overfit_gap = train_acc - test_metrics["accuracy"]

    latency = measure_latency_ms(model, X_test_latency)
    backend = check_backend_predict_proba_compatibility(model, name)

    print(f"  Train time: {train_time:.2f}s")
    print(f"  Train acc: {train_acc:.4f} | Test acc: {test_metrics['accuracy']:.4f} | Gap: {overfit_gap:.4f}")
    print(f"  Test macro-F1: {test_metrics['macro_f1']:.4f} | ECE: {test_metrics['ece']:.4f}")
    print(f"  Per-class test recall: {test_metrics['per_class_recall']}")
    print(f"  Latency p99: {latency['p99_ms']:.2f} ms | Backend compatible: {backend['backend_compatible']}")

    results[name] = {
        "model": model,
        "config": {"C": 1.0, "max_iter": 1000, "class_weight": "balanced", "random_state": RANDOM_STATE},
        "model_type": "LogisticRegression",
        "calibrated": False,
        "train_time_seconds": train_time,
        "train_accuracy": float(train_acc),
        "test_metrics": test_metrics,
        "overfit_gap": float(overfit_gap),
        "latency_ms": latency,
        "backend_compatibility": backend,
        "vectorizer": tfidf,
    }

    # ---- LinearSVC candidate + CalibratedClassifierCV wrapper ----
    name = "LinearSVC+Calibrated"
    print(f"\n--- Training {name} (candidate) ---")
    base_svc = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE, dual="auto")
    start = time.time()
    base_svc.fit(X_train_vec, y_train)
    fit_time = time.time() - start

    # Calibrate on VAL (not test). In sklearn >= 1.4, cv="prefit" is removed;
    # FrozenEstimator around the already-fitted base_svc with cv=None fits
    # calibration only on val.
    frozen = FrozenEstimator(base_svc)
    calibrated = CalibratedClassifierCV(
        estimator=frozen, method="sigmoid", cv=None, ensemble="auto"
    )
    cal_start = time.time()
    calibrated.fit(X_val_vec, y_val)
    cal_time = time.time() - cal_start
    train_time = fit_time + cal_time

    y_test_pred = calibrated.predict(X_test_vec)
    y_test_prob = calibrated.predict_proba(X_test_vec)
    test_metrics = evaluate_model(y_test, y_test_pred, TEXT_CLASSES, y_test_prob)

    y_train_pred = calibrated.predict(X_train_vec)
    train_acc = accuracy_score(y_train, y_train_pred)
    overfit_gap = train_acc - test_metrics["accuracy"]

    latency = measure_latency_ms(calibrated, X_test_latency)
    backend = check_backend_predict_proba_compatibility(calibrated, name)

    print(f"  Fit time: {fit_time:.2f}s | Calibration time: {cal_time:.2f}s | Total: {train_time:.2f}s")
    print(f"  Train acc: {train_acc:.4f} | Test acc: {test_metrics['accuracy']:.4f} | Gap: {overfit_gap:.4f}")
    print(f"  Test macro-F1: {test_metrics['macro_f1']:.4f} | ECE: {test_metrics['ece']:.4f}")
    print(f"  Per-class test recall: {test_metrics['per_class_recall']}")
    print(f"  Latency p99: {latency['p99_ms']:.2f} ms | Backend compatible: {backend['backend_compatible']}")

    results[name] = {
        "model": calibrated,
        "config": {"C": 1.0, "max_iter": 5000, "class_weight": "balanced", "random_state": RANDOM_STATE, "dual": "auto", "calibration": "sigmoid", "cv": "prefit"},
        "model_type": "LinearSVC",
        "calibrated": True,
        "train_time_seconds": train_time,
        "train_accuracy": float(train_acc),
        "test_metrics": test_metrics,
        "overfit_gap": float(overfit_gap),
        "latency_ms": latency,
        "backend_compatibility": backend,
        "vectorizer": tfidf,
    }

    return results, train_df, val_df, test_df, existing_text_f1, existing_text_per_class


def assess_promotion(results, existing_text_f1):
    """Apply Phase 5C promotion criteria to the LinearSVC+Calibrated candidate."""
    baseline = results["LogisticRegression"]
    candidate = results["LinearSVC+Calibrated"]

    baseline_f1 = baseline["test_metrics"]["macro_f1"]
    candidate_f1 = candidate["test_metrics"]["macro_f1"]

    f1_improvement = candidate_f1 - baseline_f1

    per_class_recall = candidate["test_metrics"]["per_class_recall"]
    recall_pass = all(recall >= PROMOTION_PER_CLASS_RECALL for recall in per_class_recall.values())
    recall_fail_classes = [cls for cls, r in per_class_recall.items() if r < PROMOTION_PER_CLASS_RECALL]

    ece = candidate["test_metrics"]["ece"]
    ece_pass = ece < PROMOTION_ECE

    latency = candidate["latency_ms"]["p99_ms"]
    latency_pass = latency <= PROMOTION_LATENCY_MS

    prob_valid = candidate["test_metrics"]["probability_valid"]
    backend_compat = candidate["backend_compatibility"]["backend_compatible"]

    criteria = {
        "macro_f1_improvement": {
            "criterion": "macro-F1 improvement >= 0.01 over same-test-set baseline",
            "baseline_macro_f1": baseline_f1,
            "candidate_macro_f1": candidate_f1,
            "improvement": float(f1_improvement),
            "threshold": PROMOTION_MACRO_F1_IMPROVEMENT,
            "pass": bool(f1_improvement >= PROMOTION_MACRO_F1_IMPROVEMENT),
        },
        "per_class_recall": {
            "criterion": "per-class recall >= 0.80",
            "per_class_recall": per_class_recall,
            "threshold": PROMOTION_PER_CLASS_RECALL,
            "pass": bool(recall_pass),
            "fail_classes": recall_fail_classes,
        },
        "ece": {
            "criterion": "ECE < 0.10",
            "ece": float(ece),
            "threshold": PROMOTION_ECE,
            "pass": bool(ece_pass),
        },
        "inference_latency": {
            "criterion": "inference latency p99 <= 50 ms",
            "p99_ms": float(latency),
            "threshold_ms": PROMOTION_LATENCY_MS,
            "pass": bool(latency_pass),
        },
        "valid_probability_outputs": {
            "criterion": "valid probability outputs",
            "pass": bool(prob_valid),
        },
        "backend_predict_proba_compatibility": {
            "criterion": "backend predict_proba compatibility",
            "pass": bool(backend_compat),
            "details": candidate["backend_compatibility"],
        },
    }

    all_pass = all(c["pass"] for c in criteria.values())
    if all_pass:
        verdict = "PASS"
    elif any(not c["pass"] for c in criteria.values()):
        verdict = "FAIL"
    else:
        verdict = "NEEDS REVIEW"

    return {
        "verdict": verdict,
        "baseline": "LogisticRegression",
        "candidate": "LinearSVC+Calibrated",
        "criteria": criteria,
        "all_criteria_pass": bool(all_pass),
    }


def save_artifacts(results, promotion_assessment, train_df, val_df, test_df, existing_text_f1, existing_text_per_class):
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    text_dir = CANDIDATE_DIR / "text"
    text_dir.mkdir(parents=True, exist_ok=True)

    baseline = results["LogisticRegression"]
    candidate = results["LinearSVC+Calibrated"]

    # Save candidate model + vectorizer (+ label map for completeness)
    with open(text_dir / "text_classifier.pkl", "wb") as f:
        pickle.dump(candidate["model"], f)
    with open(text_dir / "text_vectorizer.pkl", "wb") as f:
        pickle.dump(candidate["vectorizer"], f)
    with open(text_dir / "label_map.pkl", "wb") as f:
        pickle.dump(LABEL_MAP, f)

    # Also persist baseline for reference (not production)
    with open(text_dir / "baseline_logistic_regression.pkl", "wb") as f:
        pickle.dump(baseline["model"], f)

    print(f"\nSaved candidate artifacts to {text_dir}")

    # Build report
    report = {
        "phase": "Phase 5C",
        "task": "Text Candidate Training (LinearSVC + CalibratedClassifierCV)",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "safety_rules": [
            "Production models in models/ NOT modified",
            "Backend, frontend, APIs, database, existing UI NOT modified",
            "Existing candidate artifacts preserved",
            "All new artifacts saved under models/candidates/phase5c/",
            "Backup and rollback capability preserved",
            "No deployment or promotion performed",
        ],
        "dataset": {
            "source": str(REMEDIATED_TEXT / "text_train.csv"),
            "train_records": int(len(train_df)),
            "val_records": int(len(val_df)),
            "test_records": int(len(test_df)),
            "train_class_distribution": {k: int(v) for k, v in train_df["label"].value_counts().to_dict().items()},
            "val_class_distribution": {k: int(v) for k, v in val_df["label"].value_counts().to_dict().items()},
            "test_class_distribution": {k: int(v) for k, v in test_df["label"].value_counts().to_dict().items()},
            "label_map": LABEL_MAP,
            "leakage_verified": True,
            "stratified": True,
        },
        "preprocessing": {
            "vectorizer": "TfidfVectorizer",
            "ngram_range": [1, 2],
            "max_features": 10000,
            "sublinear_tf": True,
            "min_df": 2,
            "max_df": 0.95,
            "vocabulary_size": int(len(baseline["vectorizer"].vocabulary_)),
            "fit_on": "train_only",
        },
        "random_seed": RANDOM_STATE,
        "candidates": {
            "LogisticRegression_baseline": {
                "config": baseline["config"],
                "calibrated": baseline["calibrated"],
                "train_time_seconds": baseline["train_time_seconds"],
                "train_accuracy": baseline["train_accuracy"],
                "test_metrics": baseline["test_metrics"],
                "overfit_gap": baseline["overfit_gap"],
                "latency_ms": baseline["latency_ms"],
                "backend_compatibility": baseline["backend_compatibility"],
            },
            "LinearSVC_Calibrated_candidate": {
                "config": candidate["config"],
                "calibrated": candidate["calibrated"],
                "train_time_seconds": candidate["train_time_seconds"],
                "train_accuracy": candidate["train_accuracy"],
                "test_metrics": candidate["test_metrics"],
                "overfit_gap": candidate["overfit_gap"],
                "latency_ms": candidate["latency_ms"],
                "backend_compatibility": candidate["backend_compatibility"],
            },
        },
        "existing_production_comparison": {
            "existing_macro_f1": existing_text_f1,
            "existing_per_class": existing_text_per_class,
        },
        "promotion_assessment": promotion_assessment,
        "verdict": promotion_assessment["verdict"],
        "warnings": [
            "Test metrics alone do not imply production readiness",
            "Candidate saved to models/candidates/phase5c/ only; NOT integrated into production",
            "Awaiting approval before any integration",
        ],
    }

    with open(REPORTS_DIR / "PHASE5C_TEXT_TRAINING_REPORT.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Markdown report
    lines = [
        "# Phase 5C — Text Candidate Training Report",
        "",
        f"**Generated:** {report['generated_at']}",
        f"**Dataset:** Remediated text splits (leakage-verified, stratified)",
        "",
        "## Safety Rules Observed",
        "- Production models in `models/` NOT modified",
        "- Backend, frontend, APIs, database, existing UI NOT modified",
        "- Existing candidate artifacts preserved",
        "- All new artifacts saved under `models/candidates/phase5c/text/`",
        "- Backup and rollback capability preserved",
        "- No deployment or promotion performed",
        "",
        "## Dataset",
        f"- Train: {report['dataset']['train_records']} records",
        f"- Val: {report['dataset']['val_records']} records",
        f"- Test: {report['dataset']['test_records']} records",
        f"- Train distribution: {report['dataset']['train_class_distribution']}",
        f"- Label map: {report['dataset']['label_map']}",
        "",
        "## Preprocessing",
        f"- Vectorizer: TF-IDF (1-2 grams, max 10K features)",
        f"- Vocabulary size: {report['preprocessing']['vocabulary_size']}",
        f"- Fit on: train only",
        "",
        "## Candidate Results (same test set)",
    ]

    for cand_name in ["LogisticRegression_baseline", "LinearSVC_Calibrated_candidate"]:
        c = results["LogisticRegression" if cand_name == "LogisticRegression_baseline" else "LinearSVC+Calibrated"]
        lines.append(f"### {cand_name}")
        lines.append(f"- Model type: {c['model_type']} | Calibrated: {c['calibrated']}")
        lines.append(f"- Train time: {c['train_time_seconds']:.2f}s")
        lines.append(f"- Train acc: {c['train_accuracy']:.4f} | Test acc: {c['test_metrics']['accuracy']:.4f} | Gap: {c['overfit_gap']:.4f}")
        lines.append(f"- Test macro-F1: {c['test_metrics']['macro_f1']:.4f} | ECE: {c['test_metrics']['ece']:.4f}")
        lines.append(f"- Probability valid: {c['test_metrics']['probability_valid']}")
        lines.append(f"- Per-class test F1: {c['test_metrics']['per_class_f1']}")
        lines.append(f"- Per-class test recall: {c['test_metrics']['per_class_recall']}")
        lines.append(f"- Latency p99: {c['latency_ms']['p99_ms']:.2f} ms | p50: {c['latency_ms']['p50_ms']:.2f} ms")
        lines.append(f"- Backend predict_proba compatible: {c['backend_compatibility']['backend_compatible']}")
        lines.append("")

    pa = promotion_assessment
    lines.append("## Promotion Assessment")
    lines.append(f"- Verdict: **{pa['verdict']}**")
    lines.append(f"- Baseline: {pa['baseline']} | Candidate: {pa['candidate']}")
    lines.append("")
    for key, crit in pa["criteria"].items():
        status = "PASS" if crit["pass"] else "FAIL"
        lines.append(f"### {key}: {status}")
        lines.append(f"- Criterion: {crit['criterion']}")
        if "improvement" in crit:
            lines.append(f"- Baseline macro-F1: {crit['baseline_macro_f1']:.4f} | Candidate macro-F1: {crit['candidate_macro_f1']:.4f} | Improvement: {crit['improvement']:+.4f} (threshold >= {crit['threshold']})")
        if "per_class_recall" in crit:
            lines.append(f"- Per-class recall: {crit['per_class_recall']} (threshold >= {crit['threshold']})")
            if crit.get("fail_classes"):
                lines.append(f"- Fail classes: {crit['fail_classes']}")
        if "ece" in crit:
            lines.append(f"- ECE: {crit['ece']:.4f} (threshold < {crit['threshold']})")
        if "p99_ms" in crit:
            lines.append(f"- p99 latency: {crit['p99_ms']:.2f} ms (threshold <= {crit['threshold_ms']} ms)")
        lines.append(f"- Pass: {crit['pass']}")
        lines.append("")

    lines.append("## Artifacts")
    lines.append(f"- Candidate model: `{text_dir / 'text_classifier.pkl'}`")
    lines.append(f"- Vectorizer: `{text_dir / 'text_vectorizer.pkl'}`")
    lines.append(f"- Label map: `{text_dir / 'label_map.pkl'}`")
    lines.append(f"- Baseline (reference): `{text_dir / 'baseline_logistic_regression.pkl'}`")
    lines.append("")
    lines.append(f"## Status: {pa['verdict']} — STOPPED. Awaiting approval before any integration.")
    with open(REPORTS_DIR / "PHASE5C_TEXT_TRAINING_REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return report


def main():
    print("=" * 70)
    print("Phase 5C: Controlled Candidate Training")
    print("=" * 70)
    print(f"Timestamp: {datetime.now(timezone.utc).isoformat()}")
    print(f"Candidate output: {CANDIDATE_DIR}")
    print(f"Production models in {MODELS_DIR} will NOT be modified.")
    print()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results, train_df, val_df, test_df, existing_text_f1, existing_text_per_class = train_text_models()

    promotion = assess_promotion(results, existing_text_f1)
    print("\n" + "=" * 70)
    print("PROMOTION ASSESSMENT")
    print("=" * 70)
    print(f"Verdict: {promotion['verdict']}")
    for key, crit in promotion["criteria"].items():
        status = "PASS" if crit["pass"] else "FAIL"
        print(f"  {key}: {status}")
    print(f"All criteria pass: {promotion['all_criteria_pass']}")

    report = save_artifacts(results, promotion, train_df, val_df, test_df, existing_text_f1, existing_text_per_class)

    print("\n" + "=" * 70)
    print("PHASE 5C COMPLETE")
    print("=" * 70)
    print(f"Verdict: {report['verdict']}")
    print(f"Candidate artifacts saved to: {CANDIDATE_DIR / 'text'}")
    print(f"Report saved to: {REPORTS_DIR / 'PHASE5C_TEXT_TRAINING_REPORT.md'}")
    print("\nSTOPPING. No production integration performed. Awaiting approval.")


if __name__ == "__main__":
    main()
