"""
Phase 2: URL Data Cleaning Script — Cyber Shield AI
Reproducible pipeline: loads raw URL datasets → cleans → maps labels → dedups → balances → saves processed splits.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent.parent
RAW_URL = BASE / "data" / "raw" / "url"
PROCESSED_URL = BASE / "data" / "processed" / "url"
METADATA_DIR = BASE / "data" / "metadata"
REPORTS_DIR = BASE / "reports"

PROCESSED_URL.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}
LABEL_REVERSE = {v: k for k, v in LABEL_MAP.items()}

# Source dataset provenance
URL_SOURCES = [
    {
        "id": "phishtank_online",
        "name": "PhishTank Online Valid",
        "url": "https://data.phishtank.com/data/online-valid.csv",
        "license": "Free public (Cisco Talos)",
        "citation": "PhishTank by Cisco Talos",
        "raw_file": "phishtank_online_valid.csv",
        "label_mapping": {"all": "phishing"},
        "note": "Sampled 5000 phishing URLs to balance",
    },
    {
        "id": "phish_benign",
        "name": "PhishingURLsANDBenignURLs (Mitake)",
        "url": "https://huggingface.co/datasets/Mitake/PhishingURLsANDBenignURLs",
        "license": "MIT / CC-BY",
        "citation": "HuggingFace dataset Mitake/PhishingURLsANDBenignURLs",
        "raw_file": "phish_benign_urls.csv",
        "label_mapping": {"0": "safe", "1": "phishing"},
    },
    {
        "id": "tranco_top1m",
        "name": "Tranco Top 1M",
        "url": "https://tranco-list.eu/",
        "license": "Research use",
        "citation": "Le Pochat et al., Tranco list",
        "raw_file": "tranco_top_1m.csv",
        "label_mapping": {"all": "safe"},
        "note": "Download failed (HTML returned); not used. PhishBenign benign URLs used instead.",
        "available": False,
    },
    {
        "id": "urlhaus_recent",
        "name": "URLhaus Recent",
        "url": "https://urlhaus.abuse.ch/downloads/",
        "license": "Requires Auth-Key since Oct 2026",
        "citation": "abuse.ch URLhaus",
        "raw_file": "urlhaus_recent.csv",
        "label_mapping": {"all": "phishing"},
        "note": "Auth-Key required since Oct 2026; not used.",
        "available": False,
    },
]


def clean_url(u: str) -> str:
    if not isinstance(u, str):
        return ""
    u = u.strip()
    # Remove surrounding whitespace, ensure valid URL-like string
    return u


def load_phishtank():
    df = pd.read_csv(RAW_URL / "phishtank_online_valid.csv")
    # Keep only verified online phishing URLs
    df = df[(df.get("verified") == "yes") & (df.get("online") == "yes")]
    urls = df["url"].astype(str).dropna().unique()
    # Sample 5000 to balance with benign
    sample = pd.Series(urls).sample(n=min(5000, len(urls)), random_state=42)
    out = pd.DataFrame({"url": sample.map(lambda u: clean_url(u)), "label": "phishing", "source": "phishtank_online"})
    return out


def load_phish_benign():
    df = pd.read_csv(RAW_URL / "phish_benign_urls.csv")
    out = pd.DataFrame()
    out["url"] = df["url"].astype(str).map(clean_url)
    out["label"] = df["label"].map({0: "safe", 1: "phishing"})
    out["source"] = "phish_benign"
    out = out.dropna(subset=["label"])
    out = out[out["url"].str.len() > 3]
    return out


def load_tranco():
    # Tranco download failed (HTML returned). Not used.
    print("Skipping tranco_top_1m.csv: download failed (HTML returned)")
    return pd.DataFrame(columns=["url", "label", "source"])


def load_urlhaus():
    # URLhaus requires Auth-Key since Oct 2026. Not used.
    print("Skipping urlhaus_recent.csv: Auth-Key required")
    return pd.DataFrame(columns=["url", "label", "source"])


def save_provenance(url_frames):
    """Save per-source provenance metadata."""
    provenance = []
    for src in URL_SOURCES:
        src_id = src["id"]
        frame = next((f for f in url_frames if len(f) > 0 and f["source"].iloc[0] == src_id), None)
        if frame is not None:
            count = len(frame)
            labels = frame["label"].value_counts().to_dict()
        else:
            count = 0
            labels = {}
        provenance.append({
            "source_id": src_id,
            "name": src["name"],
            "url": src["url"],
            "license": src["license"],
            "citation": src.get("citation", ""),
            "raw_file": src["raw_file"],
            "label_mapping": src["label_mapping"],
            "records_used": count,
            "label_distribution": labels,
            "available": src.get("available", True),
            "notes": src.get("note", ""),
        })
    out_path = METADATA_DIR / "url_provenance.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sources": provenance,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved URL provenance: {out_path}")
    return provenance


def main():
    print("=" * 60)
    print("Phase 2: URL Data Cleaning")
    print("=" * 60)

    loaders = [
        ("PhishTank", load_phishtank),
        ("PhishBenign", load_phish_benign),
        ("Tranco Top 1M", load_tranco),
        ("URLhaus Recent", load_urlhaus),
    ]

    frames = []
    for name, loader in loaders:
        try:
            df = loader()
            frames.append(df)
            print(f"  {name}: {len(df)} records  {df['label'].value_counts().to_dict() if len(df) else 'empty'}")
        except Exception as e:
            print(f"  {name}: ERROR - {e}")
            frames.append(pd.DataFrame(columns=["url", "label", "source"]))

    # Combine
    url_df = pd.concat(frames, ignore_index=True)
    print(f"\nCombined: {len(url_df)} records")

    # Deduplicate on URL
    before = len(url_df)
    url_df = url_df.drop_duplicates(subset=["url"]).reset_index(drop=True)
    print(f"After dedup: {len(url_df)} (removed {before - len(url_df)} duplicates)")

    # Balance: cap safe at 12,000
    safe_df = url_df[url_df["label"] == "safe"]
    other_df = url_df[url_df["label"] != "safe"]
    if len(safe_df) > 12000:
        safe_df = safe_df.sample(n=12000, random_state=42)
    url_df = pd.concat([safe_df, other_df], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"After safe cap: {len(url_df)}")
    print(f"Label distribution: {url_df['label'].value_counts().to_dict()}")

    # Add label_encoded
    url_df["label_encoded"] = url_df["label"].map(LABEL_MAP)

    # Save full cleaned dataset
    full_path = PROCESSED_URL / "url_dataset_full.csv"
    url_df.to_csv(full_path, index=False, encoding="utf-8")
    print(f"Saved full cleaned: {full_path}")

    # Train/Val/Test split (70/15/15) stratified
    X = url_df["url"]
    y = url_df["label_encoded"]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)

    train_df = pd.DataFrame({"url": X_tr, "label_encoded": y_tr})
    train_df["label"] = train_df["label_encoded"].map(LABEL_REVERSE)
    val_df = pd.DataFrame({"url": X_val, "label_encoded": y_val})
    val_df["label"] = val_df["label_encoded"].map(LABEL_REVERSE)
    test_df = pd.DataFrame({"url": X_te, "label_encoded": y_te})
    test_df["label"] = test_df["label_encoded"].map(LABEL_REVERSE)

    train_path = PROCESSED_URL / "url_train.csv"
    val_path = PROCESSED_URL / "url_val.csv"
    test_path = PROCESSED_URL / "url_test.csv"
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    val_df.to_csv(val_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")
    print(f"\nSplits: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    # Save provenance
    provenance = save_provenance(frames)

    # Quality report
    quality = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "url",
        "total_raw_records": sum(len(f) for f in frames),
        "total_cleaned": len(url_df),
        "duplicates_removed": before - len(url_df),
        "safe_capped": len(safe_df) == 12000,
        "final_distribution": url_df["label"].value_counts().to_dict(),
        "split": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "label_map": LABEL_MAP,
        "provenance_sources": len([p for p in provenance if p["records_used"] > 0]),
        "unavailable_sources": [p["source_id"] for p in provenance if not p.get("available", True)],
    }
    with open(REPORTS_DIR / "url_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2, ensure_ascii=False)
    print(f"Saved quality report: {REPORTS_DIR / 'url_quality_report.json'}")

    # Save split info for traceability
    split_info = {
        "train_indices": train_df.index.tolist(),
        "val_indices": val_df.index.tolist(),
        "test_indices": test_df.index.tolist(),
        "random_state": 42,
        "stratified": True,
    }
    with open(PROCESSED_URL / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    print("\n" + "=" * 60)
    print("URL cleaning complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()