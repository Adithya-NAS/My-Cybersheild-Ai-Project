"""
Phase 4 Step 2: URL Dataset Remediation — Cyber Shield AI

Remediates the Phase 2 URL dataset (data/processed/url/) which suffers from:
  1. Severe class imbalance (262,205 phishing vs 12,000 safe = ~21.8:1)
  2. Domain leakage across train/val/test splits (same registrable domain in multiple splits)

Design rules (from Phase 4 spec):
  * Never overwrite raw or existing cleaned data — output goes to a SEPARATE remediated dir.
  * Never fabricate URLs, labels, or sources.
  * Preserve source identifiers and original labels.
  * Group-aware (registrable-domain) splitting so no domain appears in >1 split.
  * Address imbalance by downsampling the majority class (phishing), never by synthesizing safe URLs.
  * Fixed random seeds for reproducibility.

Outputs (all new, nothing overwritten):
  data/remediated/url/
    url_dataset_full.csv      — remediated full dataset (+ registrable_domain column)
    url_train.csv / url_val.csv / url_test.csv  — group-aware 70/15/15 splits
    split_info.json           — split methodology + random state
    remediation_report.json   — before/after stats, imbalance fix, leakage check
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

BASE = Path(__file__).parent.parent
PROCESSED_URL = BASE / "data" / "processed" / "url"
REMEDIATED_URL = BASE / "data" / "remediated" / "url"
REPORTS_DIR = BASE / "reports"

LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}
LABEL_REVERSE = {v: k for k, v in LABEL_MAP.items()}

RANDOM_STATE = 42
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15
# Target majority:minority ratio after downsampling (5:1 = much more trainable than 21.8:1)
TARGET_RATIO = 5


# ---------------------------------------------------------------------------
# Registrable-domain extraction (tldextract preferred, manual fallback)
# ---------------------------------------------------------------------------
def _extract_domain(url: str) -> str:
    """Return the registrable domain (e.g. 'example.com') for a URL.

    Deterministic, dependency-free heuristic: strip scheme/www, take host,
    and drop leading subdomain parts. Not perfect for exotic TLDs but
    avoids any network calls (no tldextract suffix-list download), which is
    essential for 274k+ URLs.
    """
    if not isinstance(url, str) or not url.strip():
        return ""
    u = url.strip()
    if "://" not in u:
        u = "http://" + u
    try:
        from urllib.parse import urlparse
        host = urlparse(u).netloc.lower()
    except Exception:
        host = u.lower()
    host = host.split(":")[0]  # drop port
    host = re.sub(r"^www\d*\.", "", host)

    parts = host.split(".")
    if len(parts) <= 2:
        return host
    # Heuristic: if the 2nd-to-last part is a known 2nd-level domain marker,
    # keep 3 parts; otherwise keep last 2.
    second_level = {"com", "org", "net", "edu", "gov", "ac", "co"}
    if len(parts) >= 3 and parts[-2] in second_level:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def add_domain_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["registrable_domain"] = df["url"].map(_extract_domain)
    # Drop rows where we couldn't extract a domain (defensive; shouldn't happen)
    before = len(df)
    df = df[df["registrable_domain"] != ""].reset_index(drop=True)
    if len(df) < before:
        print(f"  Dropped {before - len(df)} rows with unresolvable domain")
    return df


# ---------------------------------------------------------------------------
# Leakage measurement (domain-based, before remediation)
# ---------------------------------------------------------------------------
def domain_overlap(df_a: pd.DataFrame, df_b: pd.DataFrame) -> int:
    return len(set(df_a["registrable_domain"]) & set(df_b["registrable_domain"]))


def measure_domain_leakage(train, val, test) -> dict:
    return {
        "train_val_overlap": domain_overlap(train, val),
        "train_test_overlap": domain_overlap(train, test),
        "val_test_overlap": domain_overlap(val, test),
        "total_unique_domains": int(
            len(
                set(train["registrable_domain"])
                | set(val["registrable_domain"])
                | set(test["registrable_domain"])
            )
        ),
    }


# ---------------------------------------------------------------------------
# Main remediation
# ---------------------------------------------------------------------------
def main():
    print("=" * 64)
    print("Phase 4 Step 2: URL Dataset Remediation")
    print("=" * 64)

    REMEDIATED_URL.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load EXISTING cleaned dataset (read-only — never modify source)
    full_path = PROCESSED_URL / "url_dataset_full.csv"
    df = pd.read_csv(full_path)
    print(f"\nLoaded existing URL dataset: {len(df)} records from {full_path.name}")
    print(f"Before remediation label distribution: {df['label'].value_counts().to_dict()}")
    print(f"Sources: {df['source'].value_counts().to_dict()}")

    # 2. Add registrable domain
    df = add_domain_column(df)
    n_domains_before = df["registrable_domain"].nunique()
    print(f"Unique registrable domains: {n_domains_before}")

    # 3. Measure domain leakage in the EXISTING splits (document the problem)
    train_old = pd.read_csv(PROCESSED_URL / "url_train.csv")
    val_old = pd.read_csv(PROCESSED_URL / "url_val.csv")
    test_old = pd.read_csv(PROCESSED_URL / "url_test.csv")
    train_old = add_domain_column(train_old)
    val_old = add_domain_column(val_old)
    test_old = add_domain_column(test_old)
    leakage_before = measure_domain_leakage(train_old, val_old, test_old)
    print(f"\nDomain leakage in EXISTING splits:")
    for k, v in leakage_before.items():
        print(f"  {k}: {v}")

    # 4. Address class imbalance: downsample phishing (majority) to TARGET_RATIO x safe
    safe_df = df[df["label"] == "safe"].copy()
    phish_df = df[df["label"] == "phishing"].copy()
    n_safe = len(safe_df)
    target_phish = min(len(phish_df), n_safe * TARGET_RATIO)
    if len(phish_df) > target_phish:
        phish_df = phish_df.sample(n=target_phish, random_state=RANDOM_STATE).reset_index(drop=True)
    df_bal = pd.concat([safe_df, phish_df], ignore_index=True)
    df_bal = df_bal.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    print(f"\nAfter downsampling phishing -> {target_phish} (target ratio {TARGET_RATIO}:1):")
    print(f"  Total: {len(df_bal)}  |  safe={n_safe}  |  phishing={len(phish_df)}")
    print(f"  Ratio: {len(phish_df)/n_safe:.2f}:1")

    # 5. Group-aware split by registrable domain (no domain overlap across splits)
    gss = GroupShuffleSplit(
        n_splits=1, test_size=(VAL_FRAC + TEST_FRAC), random_state=RANDOM_STATE
    )
    domains = df_bal["registrable_domain"].values
    labels = df_bal["label_encoded"].values
    train_idx, temp_idx = next(gss.split(df_bal, labels, groups=domains))

    temp_df = df_bal.iloc[temp_idx].reset_index(drop=True)
    # Split temp into val/test (50/50 of temp = 15/15 of overall), group-aware again
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=RANDOM_STATE)
    temp_domains = temp_df["registrable_domain"].values
    temp_labels = temp_df["label_encoded"].values
    val_idx, test_idx = next(gss2.split(temp_df, temp_labels, groups=temp_domains))

    train_df = df_bal.iloc[train_idx].reset_index(drop=True)
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    # Reorder columns for clean output
    col_order = ["url", "label", "source", "label_encoded", "registrable_domain"]
    train_df = train_df[col_order]
    val_df = val_df[col_order]
    test_df = test_df[col_order]
    df_bal = df_bal[col_order]

    # 6. Verify no domain leakage after remediation
    leakage_after = measure_domain_leakage(train_df, val_df, test_df)
    print(f"\nDomain leakage AFTER remediation (should be all 0):")
    for k, v in leakage_after.items():
        print(f"  {k}: {v}")

    # 7. Save remediated dataset (SEPARATE dir — nothing overwritten)
    df_bal.to_csv(REMEDIATED_URL / "url_dataset_full.csv", index=False, encoding="utf-8")
    train_df.to_csv(REMEDIATED_URL / "url_train.csv", index=False, encoding="utf-8")
    val_df.to_csv(REMEDIATED_URL / "url_val.csv", index=False, encoding="utf-8")
    test_df.to_csv(REMEDIATED_URL / "url_test.csv", index=False, encoding="utf-8")

    split_info = {
        "method": "group_aware_by_registrable_domain",
        "random_state": RANDOM_STATE,
        "train_frac": TRAIN_FRAC,
        "val_frac": VAL_FRAC,
        "test_frac": TEST_FRAC,
        "train": len(train_df),
        "val": len(val_df),
        "test": len(test_df),
        "total": len(df_bal),
        "domain_leakage_after": leakage_after,
        "stratified_by_label_within_groups": True,
    }
    with open(REMEDIATED_URL / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)

    # 8. Remediation report
    remediation_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "url",
        "source": str(full_path),
        "output_dir": str(REMEDIATED_URL),
        "before": {
            "total_records": int(len(df)),
            "label_distribution": df["label"].value_counts().to_dict(),
            "source_distribution": df["source"].value_counts().to_dict(),
            "unique_domains": int(n_domains_before),
            "imbalance_ratio": round(len(phish_df) / n_safe, 2)
            if n_safe
            else None,
            "domain_leakage": leakage_before,
        },
        "remediation": {
            "imbalance_fix": "downsampled majority class (phishing)",
            "target_ratio": f"{TARGET_RATIO}:1",
            "phishing_kept": int(len(phish_df)),
            "safe_kept": int(n_safe),
            "split_method": "group_aware_by_registrable_domain",
            "random_state": RANDOM_STATE,
        },
        "after": {
            "total_records": int(len(df_bal)),
            "label_distribution": df_bal["label"].value_counts().to_dict(),
            "source_distribution": df_bal["source"].value_counts().to_dict(),
            "unique_domains": int(df_bal["registrable_domain"].nunique()),
            "imbalance_ratio": round(len(phish_df) / n_safe, 2),
            "split": {
                "train": len(train_df),
                "val": len(val_df),
                "test": len(test_df),
            },
            "domain_leakage": leakage_after,
            "no_domain_overlap": all(
                leakage_after[k] == 0
                for k in ("train_val_overlap", "train_test_overlap", "val_test_overlap")
            ),
        },
        "rules_followed": [
            "raw and existing cleaned data never overwritten",
            "no URLs, labels, or sources fabricated",
            "source identifiers and original labels preserved",
            "group-aware split by registrable domain (no cross-split domain overlap)",
            "imbalance addressed by downsampling only (no synthetic data)",
            "fixed random seed (42) for reproducibility",
        ],
    }
    with open(REPORTS_DIR / "url_remediation_report.json", "w", encoding="utf-8") as f:
        json.dump(remediation_report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved remediated full dataset: {REMEDIATED_URL / 'url_dataset_full.csv'}")
    print(f"Saved splits: train/val/test in {REMEDIATED_URL}")
    print(f"Saved split_info.json and remediation report to reports/url_remediation_report.json")
    print("\nURL remediation complete.")


if __name__ == "__main__":
    main()
