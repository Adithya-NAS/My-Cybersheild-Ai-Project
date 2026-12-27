"""
Phase 2: Text Data Cleaning Script — Cyber Shield AI
Reproducible pipeline: loads raw text datasets → cleans → maps labels → dedups → balances → saves processed splits.
"""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent.parent
RAW_TEXT = BASE / "data" / "raw" / "text"
PROCESSED_TEXT = BASE / "data" / "processed" / "text"
METADATA_DIR = BASE / "data" / "metadata"
REPORTS_DIR = BASE / "reports"

PROCESSED_TEXT.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}
LABEL_REVERSE = {v: k for k, v in LABEL_MAP.items()}

# Source dataset provenance — update if sources change
TEXT_SOURCES = [
    {
        "id": "uci_sms_spam",
        "name": "UCI SMS Spam Collection",
        "url": "https://archive.ics.uci.edu/dataset/228/sms",
        "license": "Public domain / research use",
        "citation": "Almeida et al., ACM DOCENG 2011",
        "raw_file": "SMSSpamCollection",
        "label_mapping": {"ham": "safe", "spam": "spam"},
    },
    {
        "id": "phishing_email_zefang",
        "name": "Phishing Email Dataset (zefang-liu)",
        "url": "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset",
        "license": "MIT / CC-BY",
        "citation": "HuggingFace dataset zefang-liu/phishing-email-dataset",
        "raw_file": "phishing_email.csv",
        "label_mapping": {"Safe Email": "safe", "Phishing Email": "phishing"},
    },
    {
        "id": "phishing_texts_davidegea",
        "name": "Phishing Texts (David-Egea)",
        "url": "https://huggingface.co/datasets/David-Egea/phishing-texts",
        "license": "MIT / CC-BY",
        "citation": "HuggingFace dataset David-Egea/phishing-texts",
        "raw_file": "phishing_texts.json",
        "label_mapping": {"0": "safe", "1": "phishing"},
    },
    {
        "id": "scam_ham_india_14",
        "name": "Scam/Ham India 14 Languages",
        "url": "https://huggingface.co/datasets/anmolshrivastav/scam_ham_india_14_languages",
        "license": "CC-BY-4.0",
        "citation": "HuggingFace dataset anmolshrivastav/scam_ham_india_14_languages",
        "raw_file": "scam_ham_india_14_languages.csv",
        "label_mapping": {"ham": "safe", "scam": "scam"},
        "languages_filter": ["Hindi", "Kannada", "English", "Hinglish"],
    },
    {
        "id": "phishing_sandia",
        "name": "Phishing URL Feature Dataset (Sandia)",
        "url": "https://archive.ics.uci.edu/dataset/327/phishing+webpages",
        "license": "Public domain / research use",
        "citation": "UCI Phishing Webpages dataset",
        "raw_file": "phishing_sandia.csv",
        "label_mapping": {"0": "safe", "1": "phishing"},
        "note": "URL feature dataset with CLASS_LABEL; used only for text if text column exists, otherwise skipped",
    },
]


def clean_text(t: str) -> str:
    if not isinstance(t, str):
        return ""
    t = t.strip()
    t = re.sub(r"\s+", " ", t)
    return t


def load_uci_sms():
    rows = []
    with open(RAW_TEXT / "SMSSpamCollection", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            lab, msg = parts[0].strip(), parts[1].strip()
            mapped = "spam" if lab == "spam" else "safe"
            rows.append({"text": clean_text(msg), "label": mapped, "source": "uci_sms_spam"})
    return pd.DataFrame(rows)


def load_phishing_email():
    df = pd.read_csv(RAW_TEXT / "phishing_email.csv")
    out = pd.DataFrame()
    out["text"] = df["Email Text"].astype(str).map(clean_text)
    out["label"] = df["Email Type"].astype(str).str.strip().map(
        {"Safe Email": "safe", "Phishing Email": "phishing"}
    )
    out["source"] = "phishing_email_zefang"
    out = out.dropna(subset=["label"])
    out = out[out["text"].str.len() > 5]
    return out


def load_phishing_texts():
    data = json.load(open(RAW_TEXT / "phishing_texts.json", encoding="utf-8"))
    rows = []
    for r in data:
        txt = clean_text(r.get("text", ""))
        phish = r.get("phishing", 0)
        if txt and len(txt) > 5:
            rows.append({"text": txt, "label": "phishing" if int(phish) == 1 else "safe", "source": "phishing_texts_davidegea"})
    return pd.DataFrame(rows)


def load_indian_scam():
    df = pd.read_csv(RAW_TEXT / "scam_ham_india_14_languages.csv")
    df = df[df["language"].isin(["Hindi", "Kannada", "English", "Hinglish"])]
    out = pd.DataFrame()
    out["text"] = df["text"].astype(str).map(clean_text)
    out["label"] = df["label"].astype(str).str.strip().str.lower().map({"ham": "safe", "scam": "scam"})
    out["source"] = "scam_ham_india_14"
    out = out.dropna(subset=["label"])
    out = out[out["text"].str.len() > 5]
    return out


def load_phishing_sandia():
    # This is a URL feature dataset; no usable text column. Return empty.
    # If a text column appears in future, add logic here.
    print("Skipping phishing_sandia.csv: URL feature dataset (no text column)")
    return pd.DataFrame(columns=["text", "label", "source"])


def save_provenance(text_frames):
    """Save per-source provenance metadata."""
    provenance = []
    for src in TEXT_SOURCES:
        src_id = src["id"]
        # Find frame with matching source, skip empty frames
        frame = None
        for f in text_frames:
            if len(f) > 0 and f["source"].iloc[0] == src_id:
                frame = f
                break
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
            "notes": src.get("note", ""),
        })
    out_path = METADATA_DIR / "text_provenance.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sources": provenance,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved text provenance: {out_path}")
    return provenance


def main():
    print("=" * 60)
    print("Phase 2: Text Data Cleaning")
    print("=" * 60)

    # Load all sources
    loaders = [
        ("UCI SMS", load_uci_sms),
        ("Phishing Email", load_phishing_email),
        ("Phishing Texts (David-Egea)", load_phishing_texts),
        ("Indian Scam/Ham", load_indian_scam),
        ("Phishing Sandia (URL features)", load_phishing_sandia),
    ]

    frames = []
    for name, loader in loaders:
        try:
            df = loader()
            frames.append(df)
            print(f"  {name}: {len(df)} records  {df['label'].value_counts().to_dict() if len(df) else 'empty'}")
        except Exception as e:
            print(f"  {name}: ERROR - {e}")
            frames.append(pd.DataFrame(columns=["text", "label", "source"]))

    # Combine
    text_df = pd.concat(frames, ignore_index=True)
    print(f"\nCombined: {len(text_df)} records")

    # Deduplicate on text content
    before = len(text_df)
    text_df = text_df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"After dedup: {len(text_df)} (removed {before - len(text_df)} duplicates)")

    # Balance: cap safe at 20,000 to avoid extreme imbalance
    safe_df = text_df[text_df["label"] == "safe"]
    other_df = text_df[text_df["label"] != "safe"]
    if len(safe_df) > 20000:
        safe_df = safe_df.sample(n=20000, random_state=42)
    text_df = pd.concat([safe_df, other_df], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"After safe cap: {len(text_df)}")
    print(f"Label distribution: {text_df['label'].value_counts().to_dict()}")

    # Add label_encoded
    text_df["label_encoded"] = text_df["label"].map(LABEL_MAP)

    # Save full cleaned dataset (for reference)
    full_path = PROCESSED_TEXT / "text_dataset_full.csv"
    text_df.to_csv(full_path, index=False, encoding="utf-8")
    print(f"Saved full cleaned: {full_path}")

    # Train/Val/Test split (70/15/15) stratified
    X = text_df["text"]
    y = text_df["label_encoded"]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)

    train_df = pd.DataFrame({"text": X_tr, "label_encoded": y_tr})
    train_df["label"] = train_df["label_encoded"].map(LABEL_REVERSE)
    val_df = pd.DataFrame({"text": X_val, "label_encoded": y_val})
    val_df["label"] = val_df["label_encoded"].map(LABEL_REVERSE)
    test_df = pd.DataFrame({"text": X_te, "label_encoded": y_te})
    test_df["label"] = test_df["label_encoded"].map(LABEL_REVERSE)

    train_path = PROCESSED_TEXT / "text_train.csv"
    val_path = PROCESSED_TEXT / "text_val.csv"
    test_path = PROCESSED_TEXT / "text_test.csv"
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    val_df.to_csv(val_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")
    print(f"\nSplits: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    # Save provenance
    provenance = save_provenance(frames)

    # Quality report
    quality = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "text",
        "total_raw_records": sum(len(f) for f in frames),
        "total_cleaned": len(text_df),
        "duplicates_removed": before - len(text_df),
        "safe_capped": len(safe_df) == 20000,
        "final_distribution": text_df["label"].value_counts().to_dict(),
        "split": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "label_map": LABEL_MAP,
        "language_coverage": "English, Hindi, Kannada, Hinglish (from Indian scam dataset)",
        "provenance_sources": len([p for p in provenance if p["records_used"] > 0]),
    }
    with open(REPORTS_DIR / "text_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2, ensure_ascii=False)
    print(f"Saved quality report: {REPORTS_DIR / 'text_quality_report.json'}")

    # Save split info for traceability
    split_info = {
        "train_indices": train_df.index.tolist(),
        "val_indices": val_df.index.tolist(),
        "test_indices": test_df.index.tolist(),
        "random_state": 42,
        "stratified": True,
    }
    with open(PROCESSED_TEXT / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    print("\n" + "=" * 60)
    print("Text cleaning complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()