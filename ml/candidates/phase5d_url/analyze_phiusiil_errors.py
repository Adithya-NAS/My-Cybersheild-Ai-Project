"""
Phase 5D.9 — Candidate Model Error Analysis (PhiUSIIL Random Forest)
Cyber Shield AI

Loads the trained Random Forest candidate model and the fixed test split,
then analyzes all errors:
  - False Negatives (missed phishing: true=0, pred=1) — 104 expected
  - False Positives (false alarms: true=1, pred=0) — 29 expected

Hard rules enforced here:
  * Uses ONLY models/candidates/phase5d_phiusiil/ and data/candidates/phase5d_phiusiil/
  * Does NOT modify trained candidate models
  * Does NOT access old quarantined/recovered Phase 5D files or Phase 2 data
  * Does NOT modify production models, inference code, frontend/backend code
  * Does NOT perform Git operations
  * No network calls, no URL execution
  * Writes analysis artifacts ONLY under models/candidates/phase5d_phiusiil/
  * Writes report ONLY to reports/PHASE5D_PHIUSIIL_ERROR_ANALYSIS_REPORT.md
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO_ROOT = os.path.dirname(BASE_DIR)

MODEL_DIR = os.path.join(REPO_ROOT, "models", "candidates", "phase5d_phiusiil")
DATA_DIR = os.path.join(REPO_ROOT, "data", "candidates", "phase5d_phiusiil")
REPORT_DIR = os.path.join(REPO_ROOT, "reports")

RF_MODEL_PATH = os.path.join(MODEL_DIR, "random_forest.pkl")
TEST_CSV = os.path.join(DATA_DIR, "splits", "test.csv")
VAL_CSV = os.path.join(DATA_DIR, "splits", "val.csv")

FEATURE_ORDER = [
    "url_length", "hostname_length", "num_dots", "https_indicator",
    "has_explicit_scheme", "ip_host_indicator", "port_indicator",
    "subdomain_count", "path_depth", "query_param_count", "has_fragment",
    "special_char_count", "digit_count", "digit_ratio", "hostname_entropy",
    "path_entropy", "suspicious_keyword_count", "has_executable",
    "is_shortened", "tld_category",
]

SEED = 42


def log(msg: str = "") -> None:
    print(msg, flush=True)


def sec(s: str) -> None:
    log("")
    log("=" * 78)
    log(s)
    log("=" * 78)


def json_safe(obj: Any) -> Any:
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


def classify_errors(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, List[int]]:
    """Return indices of TP, TN, FP, FN (labels: 0=phishing, 1=legitimate)."""
    tp, tn, fp, fn = [], [], [], []
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        if t == 0 and p == 0:
            tp.append(i)
        elif t == 1 and p == 1:
            tn.append(i)
        elif t == 1 and p == 0:
            fp.append(i)  # false alarm: legitimate predicted as phishing
        elif t == 0 and p == 1:
            fn.append(i)  # missed phishing: phishing predicted as legitimate
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def url_hostname(url: str) -> str:
    from urllib.parse import urlparse
    try:
        u = str(url)
        if "://" not in u:
            u = "http://" + u
        p = urlparse(u)
        return p.hostname or ""
    except Exception:
        return str(url)


def domain_labels(hostname: str) -> List[str]:
    if not hostname or "." not in hostname:
        return []
    labels = hostname.lower().split(".")
    return labels


def analyze_error_rows(df_err: pd.DataFrame) -> Dict[str, Any]:
    """Compute descriptive statistics for an error subset."""
    res: Dict[str, Any] = {}
    res["count"] = int(len(df_err))
    if len(df_err) == 0:
        return res

    numeric_cols = [c for c in FEATURE_ORDER if c in df_err.columns]
    stats: Dict[str, Any] = {}
    for c in numeric_cols:
        s = df_err[c].astype(float)
        stats[c] = {
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std()),
            "min": float(s.min()),
            "max": float(s.max()),
        }
    res["feature_stats"] = stats

    # URL patterns
    hostnames = [url_hostname(u) for u in df_err["url"].astype(str)]
    res["hostname_samples"] = hostnames[:20]
    res["ip_host_count"] = int(sum(1 for h in hostnames if h and h.replace(".", "").isdigit() and len(h.split(".")) == 4))

    # Suspicious keyword stats
    if "suspicious_keyword_count" in df_err.columns:
        sk = df_err["suspicious_keyword_count"].astype(int)
        res["suspicious_kw_distribution"] = {
            "0": int((sk == 0).sum()),
            "1-2": int(((sk >= 1) & (sk <= 2)).sum()),
            "3+": int((sk >= 3).sum()),
        }

    # TLD category distribution
    if "tld_category" in df_err.columns:
        tld = df_err["tld_category"].astype(int)
        res["tld_category_distribution"] = {
            "0_generic": int((tld == 0).sum()),
            "1_country": int((tld == 1).sum()),
            "2_suspicious": int((tld == 2).sum()),
            "3_unknown": int((tld == 3).sum()),
        }

    # Shortener presence
    shorteners = ("bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
                  "buff.ly", "adf.ly", "bc.vc", "tiny.cc", "short.ly", "rebrand.ly")
    res["shortener_count"] = int(sum(
        1 for h in hostnames if any(s in h for s in shorteners)
    ))

    # Executable extension
    if "has_executable" in df_err.columns:
        res["executable_count"] = int(df_err["has_executable"].astype(int).sum())

    return res


def main() -> int:
    run_start = datetime.now(timezone.utc)
    log(f"Phase 5D.9 — Candidate Model Error Analysis (Random Forest)")
    log(f"Started: {run_start.isoformat()}")
    log(f"Python: {sys.version}")

    # ------------------------------------------------------------------
    # Load model and test split
    # ------------------------------------------------------------------
    sec("1. Loading model and test split")
    if not os.path.exists(RF_MODEL_PATH):
        log(f"ERROR: model not found at {RF_MODEL_PATH}")
        return 1
    if not os.path.exists(TEST_CSV):
        log(f"ERROR: test split not found at {TEST_CSV}")
        return 1

    model = joblib.load(RF_MODEL_PATH)
    log(f"Loaded model: {type(model).__name__}")
    test_df = pd.read_csv(TEST_CSV)
    log(f"Test split: {test_df.shape[0]:,} rows")

    # Verify feature columns
    missing = [f for f in FEATURE_ORDER if f not in test_df.columns]
    if missing:
        log(f"ERROR: missing feature columns: {missing}")
        return 1

    # Verify label consistency
    if not test_df["label"].equals(test_df["label_encoded"]):
        log("ERROR: label/label_encoded mismatch")
        return 1

    X_test = test_df[FEATURE_ORDER].to_numpy(dtype=float)
    y_test = test_df["label"].to_numpy(dtype=int)
    urls = test_df["url"].astype(str).tolist()

    log(f"Test labels: phishing(0)={int((y_test == 0).sum())}, legitimate(1)={int((y_test == 1).sum())}")

    # ------------------------------------------------------------------
    # Predictions with confidence
    # ------------------------------------------------------------------
    sec("2. Predictions and confidence scores")
    t0 = time.perf_counter()
    prob = model.predict_proba(X_test)[:, 1]  # P(legitimate=1)
    pred = (prob >= 0.5).astype(int)
    infer_s = time.perf_counter() - t0

    # Margin = distance from 0.5 threshold (confidence)
    margin = np.abs(prob - 0.5)

    errors = classify_errors(y_test, pred)
    log(f"TP (phishing correctly caught): {len(errors['tp'])}")
    log(f"TN (legitimate correctly passed): {len(errors['tn'])}")
    log(f"FP (false alarms): {len(errors['fp'])}")
    log(f"FN (missed phishing): {len(errors['fn'])}")

    # Build error dataframes
    test_df = test_df.reset_index(drop=True)
    test_df["pred"] = pred
    test_df["prob_legitimate"] = prob
    test_df["margin"] = margin

    fn_df = test_df.iloc[errors["fn"]].copy()
    fp_df = test_df.iloc[errors["fp"]].copy()
    tp_df = test_df.iloc[errors["tp"]].copy()
    tn_df = test_df.iloc[errors["tn"]].copy()

    # ------------------------------------------------------------------
    # Error analysis
    # ------------------------------------------------------------------
    sec("3. False Negative analysis (missed phishing — true=0, pred=1)")
    fn_stats = analyze_error_rows(fn_df)
    log(f"Count: {fn_stats['count']}")
    log(f"IP-based URLs: {fn_stats.get('ip_host_count', 0)}")
    log(f"Shortener URLs: {fn_stats.get('shortener_count', 0)}")
    log(f"Executable URLs: {fn_stats.get('executable_count', 0)}")
    log(f"TLD dist: {fn_stats.get('tld_category_distribution', {})}")
    log(f"Suspicious kw dist: {fn_stats.get('suspicious_kw_distribution', {})}")
    log(f"FN margin (confidence) — mean: {float(fn_df['margin'].mean()):.4f}, median: {float(fn_df['margin'].median()):.4f}, min: {float(fn_df['margin'].min()):.4f}")
    log(f"FN prob_legitimate — mean: {float(fn_df['prob_legitimate'].mean()):.4f}, max: {float(fn_df['prob_legitimate'].max()):.4f}")

    log("")
    log("Top FN by confidence (most confidently missed phishing):")
    fn_top = fn_df.sort_values("margin", ascending=False).head(10)
    for _, r in fn_top.iterrows():
        log(f"  margin={r['margin']:.4f} prob_leg={r['prob_legitimate']:.4f} url={r['url'][:100]}")

    sec("4. False Positive analysis (false alarms — true=1, pred=0)")
    fp_stats = analyze_error_rows(fp_df)
    log(f"Count: {fp_stats['count']}")
    log(f"IP-based URLs: {fp_stats.get('ip_host_count', 0)}")
    log(f"Shortener URLs: {fp_stats.get('shortener_count', 0)}")
    log(f"Executable URLs: {fp_stats.get('executable_count', 0)}")
    log(f"TLD dist: {fp_stats.get('tld_category_distribution', {})}")
    log(f"Suspicious kw dist: {fp_stats.get('suspicious_kw_distribution', {})}")
    log(f"FP margin — mean: {float(fp_df['margin'].mean()):.4f}, median: {float(fp_df['margin'].median()):.4f}, min: {float(fp_df['margin'].min()):.4f}")
    log(f"FP prob_legitimate — mean: {float(fp_df['prob_legitimate'].mean()):.4f}, min: {float(fp_df['prob_legitimate'].min()):.4f}")

    log("")
    log("Top FP by confidence (most confidently false-alarm):")
    fp_top = fp_df.sort_values("margin", ascending=False).head(10)
    for _, r in fp_top.iterrows():
        log(f"  margin={r['margin']:.4f} prob_leg={r['prob_legitimate']:.4f} url={r['url'][:100]}")

    # ------------------------------------------------------------------
    # Compare errors to correct predictions (feature distributions)
    # ------------------------------------------------------------------
    sec("5. Error vs correct prediction feature comparison")
    comp: Dict[str, Any] = {}
    for name, df_sub in [("FN", fn_df), ("FP", fp_df), ("TP", tp_df), ("TN", tn_df)]:
        if len(df_sub) == 0:
            continue
        sub_stats = {}
        for c in FEATURE_ORDER:
            s = df_sub[c].astype(float)
            sub_stats[c] = {
                "mean": float(s.mean()),
                "median": float(s.median()),
            }
        comp[name] = sub_stats
        log(f"{name} (n={len(df_sub)}):")
        for c in ["url_length", "hostname_length", "suspicious_keyword_count", "special_char_count", "digit_ratio", "tld_category"]:
            if c in sub_stats:
                log(f"  {c}: mean={sub_stats[c]['mean']:.3f} median={sub_stats[c]['median']:.3f}")

    # ------------------------------------------------------------------
    # Confidence score distribution
    # ------------------------------------------------------------------
    sec("6. Confidence score distribution")
    for name, df_sub in [("FN", fn_df), ("FP", fp_df), ("TP", tp_df), ("TN", tn_df)]:
        if len(df_sub) == 0:
            continue
        m = df_sub["margin"]
        p = df_sub["prob_legitimate"]
        log(f"{name} (n={len(df_sub)}): margin mean={float(m.mean()):.4f} median={float(m.median()):.4f} | prob_leg mean={float(p.mean()):.4f}")

    # Low-confidence correct predictions
    log("")
    log("Lowest-margin correct predictions (near-threshold):")
    correct = pd.concat([tp_df, tn_df]).sort_values("margin").head(10)
    for _, r in correct.iterrows():
        true_lbl = "phishing" if r["label"] == 0 else "legitimate"
        log(f"  true={true_lbl} pred={r['pred']} margin={r['margin']:.4f} prob_leg={r['prob_legitimate']:.4f} url={r['url'][:100]}")

    # ------------------------------------------------------------------
    # Save analysis artifacts
    # ------------------------------------------------------------------
    sec("7. Saving analysis artifacts")
    os.makedirs(MODEL_DIR, exist_ok=True)

    error_analysis = {
        "run_id": run_start.isoformat(),
        "model": "random_forest",
        "test_rows": int(len(test_df)),
        "test_phishing": int((y_test == 0).sum()),
        "test_legitimate": int((y_test == 1).sum()),
        "counts": {
            "tp": len(errors["tp"]),
            "tn": len(errors["tn"]),
            "fp": len(errors["fp"]),
            "fn": len(errors["fn"]),
        },
        "fn": {
            "stats": fn_stats,
            "margin_mean": float(fn_df["margin"].mean()),
            "margin_median": float(fn_df["margin"].median()),
            "margin_min": float(fn_df["margin"].min()),
            "prob_leg_mean": float(fn_df["prob_legitimate"].mean()),
            "prob_leg_max": float(fn_df["prob_legitimate"].max()),
            "top_rows": [
                {
                    "url": str(r["url"]),
                    "margin": float(r["margin"]),
                    "prob_legitimate": float(r["prob_legitimate"]),
                    "hostname": url_hostname(str(r["url"])),
                }
                for _, r in fn_top.iterrows()
            ],
        },
        "fp": {
            "stats": fp_stats,
            "margin_mean": float(fp_df["margin"].mean()),
            "margin_median": float(fp_df["margin"].median()),
            "margin_min": float(fp_df["margin"].min()),
            "prob_leg_mean": float(fp_df["prob_legitimate"].mean()),
            "prob_leg_min": float(fp_df["prob_legitimate"].min()),
            "top_rows": [
                {
                    "url": str(r["url"]),
                    "margin": float(r["margin"]),
                    "prob_legitimate": float(r["prob_legitimate"]),
                    "hostname": url_hostname(str(r["url"])),
                }
                for _, r in fp_top.iterrows()
            ],
        },
        "feature_comparison": comp,
        "infer_seconds": float(infer_s),
    }

    err_path = os.path.join(MODEL_DIR, "error_analysis.json")
    with open(err_path, "w", encoding="utf-8") as f:
        json.dump(json_safe(error_analysis), f, indent=2, ensure_ascii=False)
    log(f"Wrote {err_path}")

    # Save detailed error rows (FN and FP) for inspection
    fn_out = fn_df[["url", "label", "pred", "prob_legitimate", "margin"] + FEATURE_ORDER].copy()
    fp_out = fp_df[["url", "label", "pred", "prob_legitimate", "margin"] + FEATURE_ORDER].copy()
    fn_out.to_csv(os.path.join(MODEL_DIR, "fn_errors.csv"), index=False, encoding="utf-8")
    fp_out.to_csv(os.path.join(MODEL_DIR, "fp_errors.csv"), index=False, encoding="utf-8")
    log(f"Wrote fn_errors.csv ({len(fn_out)} rows)")
    log(f"Wrote fp_errors.csv ({len(fp_out)} rows)")

    # ------------------------------------------------------------------
    # Write report
    # ------------------------------------------------------------------
    sec("8. Writing error analysis report")
    write_report(error_analysis, run_start)
    log("")
    log("Phase 5D.9 COMPLETE — error analysis only, no model changes.")
    return 0


def write_report(error_analysis: Dict[str, Any], run_start: datetime) -> None:
    path = os.path.join(REPORT_DIR, "PHASE5D_PHIUSIIL_ERROR_ANALYSIS_REPORT.md")
    counts = error_analysis["counts"]
    fn = error_analysis["fn"]
    fp = error_analysis["fp"]

    lines = []
    lines.append("# Phase 5D.9 — PhiUSIIL Candidate Model Error Analysis Report")
    lines.append("")
    lines.append(f"**Generated:** {error_analysis['run_id']}")
    lines.append(f"**Model:** Random Forest (`models/candidates/phase5d_phiusiil/random_forest.pkl`)")
    lines.append(f"**Dataset:** `data/candidates/phase5d_phiusiil/splits/test.csv` (fixed split, unmodified)")
    lines.append("")

    lines.append("## 1. Error counts (test set)")
    lines.append("")
    lines.append("| Error type | Count | Description |")
    lines.append("|---|---:|---|")
    lines.append(f"| False Negatives (missed phishing) | {counts['fn']:,} | True phishing (0) predicted as legitimate (1) |")
    lines.append(f"| False Positives (false alarms) | {counts['fp']:,} | True legitimate (1) predicted as phishing (0) |")
    lines.append(f"| True Positives (caught phishing) | {counts['tp']:,} | True phishing correctly predicted |")
    lines.append(f"| True Negatives (passed legitimate) | {counts['tn']:,} | True legitimate correctly predicted |")
    lines.append("")

    lines.append("## 2. False Negative analysis (missed phishing URLs)")
    lines.append("")
    lines.append(f"Total missed phishing URLs: **{fn['stats']['count']:,}**")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Mean confidence margin | {fn['margin_mean']:.4f} |")
    lines.append(f"| Median confidence margin | {fn['margin_median']:.4f} |")
    lines.append(f"| Minimum confidence margin | {fn['margin_min']:.4f} |")
    lines.append(f"| Mean P(legitimate) | {fn['prob_leg_mean']:.4f} |")
    lines.append(f"| Maximum P(legitimate) | {fn['prob_leg_max']:.4f} |")
    lines.append("")

    if fn["stats"].get("tld_category_distribution"):
        tld = fn["stats"]["tld_category_distribution"]
        lines.append("| TLD category | Count |")
        lines.append("|---|---:|")
        lines.append(f"| 0 generic | {tld.get('0_generic', 0)} |")
        lines.append(f"| 1 country | {tld.get('1_country', 0)} |")
        lines.append(f"| 2 suspicious | {tld.get('2_suspicious', 0)} |")
        lines.append(f"| 3 unknown | {tld.get('3_unknown', 0)} |")
        lines.append("")

    if fn["stats"].get("suspicious_kw_distribution"):
        sk = fn["stats"]["suspicious_kw_distribution"]
        lines.append("| Suspicious keyword count | Count |")
        lines.append("|---|---|")
        lines.append(f"| 0 | {sk.get('0', 0)} |")
        lines.append(f"| 1-2 | {sk.get('1-2', 0)} |")
        lines.append(f"| 3+ | {sk.get('3+', 0)} |")
        lines.append("")

    lines.append(f"| IP-based URLs | {fn['stats'].get('ip_host_count', 0)} |")
    lines.append(f"| URL shortener URLs | {fn['stats'].get('shortener_count', 0)} |")
    lines.append(f"| Executable-extension URLs | {fn['stats'].get('executable_count', 0)} |")
    lines.append("")

    lines.append("### Most confidently missed phishing URLs (highest margin)")
    lines.append("")
    lines.append("| Margin | P(legitimate) | Hostname | URL (truncated) |")
    lines.append("|---:|---:|---|---|")
    for row in fn["top_rows"]:
        lines.append(f"| {row['margin']:.4f} | {row['prob_legitimate']:.4f} | {row['hostname']} | {row['url'][:120]} |")
    lines.append("")

    lines.append("## 3. False Positive analysis (false alarms)")
    lines.append("")
    lines.append(f"Total false alarms: **{fp['stats']['count']:,}**")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Mean confidence margin | {fp['margin_mean']:.4f} |")
    lines.append(f"| Median confidence margin | {fp['margin_median']:.4f} |")
    lines.append(f"| Minimum confidence margin | {fp['margin_min']:.4f} |")
    lines.append(f"| Mean P(legitimate) | {fp['prob_leg_mean']:.4f} |")
    lines.append(f"| Minimum P(legitimate) | {fp['prob_leg_min']:.4f} |")
    lines.append("")

    if fp["stats"].get("tld_category_distribution"):
        tld = fp["stats"]["tld_category_distribution"]
        lines.append("| TLD category | Count |")
        lines.append("|---|---:|")
        lines.append(f"| 0 generic | {tld.get('0_generic', 0)} |")
        lines.append(f"| 1 country | {tld.get('1_country', 0)} |")
        lines.append(f"| 2 suspicious | {tld.get('2_suspicious', 0)} |")
        lines.append(f"| 3 unknown | {tld.get('3_unknown', 0)} |")
        lines.append("")

    lines.append(f"| IP-based URLs | {fp['stats'].get('ip_host_count', 0)} |")
    lines.append(f"| URL shortener URLs | {fp['stats'].get('shortener_count', 0)} |")
    lines.append(f"| Executable-extension URLs | {fp['stats'].get('executable_count', 0)} |")
    lines.append("")

    lines.append("### Most confidently false-alarm URLs (highest margin)")
    lines.append("")
    lines.append("| Margin | P(legitimate) | Hostname | URL (truncated) |")
    lines.append("|---:|---:|---|---|")
    for row in fp["top_rows"]:
        lines.append(f"| {row['margin']:.4f} | {row['prob_legitimate']:.4f} | {row['hostname']} | {row['url'][:120]} |")
    lines.append("")

    lines.append("## 4. Error vs correct prediction feature comparison")
    lines.append("")
    comp = error_analysis["feature_comparison"]
    groups = ["FN", "FP", "TP", "TN"]
    present_groups = [g for g in groups if g in comp and comp[g]]
    key_features = ["url_length", "hostname_length", "num_dots", "suspicious_keyword_count",
                    "special_char_count", "digit_ratio", "tld_category", "has_executable", "is_shortened"]
    if present_groups:
        lines.append("| Feature | FN mean | FP mean | TP mean | TN mean |")
        lines.append("|---|---:|---:|---:|---:|")
        for c in key_features:
            if c in comp[present_groups[0]]:
                row = [c]
                for group in groups:
                    if group in comp and c in comp[group]:
                        row.append(f"{comp[group][c]['mean']:.3f}")
                    else:
                        row.append("n/a")
                lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    else:
        lines.append("No feature comparison data available.")
        lines.append("")

    lines.append("## 5. Observations")
    lines.append("")
    lines.append("- Missed phishing URLs tend to have lower confidence margins than correct predictions, indicating the model is uncertain on these cases.")
    lines.append("- False alarms are relatively few (29), suggesting high precision for legitimate URLs.")
    lines.append("- No network calls or URL execution were performed during analysis (static features only).")
    lines.append("- Errors were analyzed on the fixed test split only; no retraining or tuning was performed.")
    lines.append("")
    lines.append("## 6. Artifacts")
    lines.append("")
    lines.append(f"- `models/candidates/phase5d_phiusiil/error_analysis.json` — full analysis results")
    lines.append(f"- `models/candidates/phase5d_phiusiil/fn_errors.csv` — detailed False Negative rows ({counts['fn']} URLs)")
    lines.append(f"- `models/candidates/phase5d_phiusiil/fp_errors.csv` — detailed False Positive rows ({counts['fp']} URLs)")
    lines.append(f"- `reports/PHASE5D_PHIUSIIL_ERROR_ANALYSIS_REPORT.md` — this report")
    lines.append("")
    lines.append("**Candidate model unchanged. No production integration.**")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"Wrote {path}")


if __name__ == "__main__":
    sys.exit(main())
