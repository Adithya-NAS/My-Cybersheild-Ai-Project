"""Phase 3: Data cleaning and preprocessing pipeline for Cyber Shield AI."""
import pandas as pd
import numpy as np
import re
import json
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent.parent
RAW_TEXT = BASE / "data" / "raw" / "text"
RAW_URL = BASE / "data" / "raw" / "url"
CLEANED_TEXT = BASE / "data" / "cleaned" / "text"
CLEANED_URL = BASE / "data" / "cleaned" / "url"
CLEANED_TEXT.mkdir(parents=True, exist_ok=True)
CLEANED_URL.mkdir(parents=True, exist_ok=True)

LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}

def clean_text(t):
    if not isinstance(t, str):
        return ""
    t = t.strip()
    t = re.sub(r"\s+", " ", t)
    return t

# ---------- TEXT DATASETS ----------
text_frames = []

# 1. UCI SMS Spam Collection: tab-separated, ham/spam
try:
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
            rows.append({"text": clean_text(msg), "label": mapped})
    df = pd.DataFrame(rows)
    text_frames.append(df)
    print("UCI SMS:", len(df), df["label"].value_counts().to_dict())
except Exception as e:
    print("UCI SMS error:", e)

# 2. Phishing Email dataset (zefang-liu): Email Text, Email Type
try:
    df = pd.read_csv(RAW_TEXT / "phishing_email.csv")
    print("Phishing Email cols:", list(df.columns))
    out = pd.DataFrame()
    out["text"] = df["Email Text"].astype(str).map(clean_text)
    out["label"] = df["Email Type"].astype(str).str.strip().str.lower().map(
        {"safe email": "safe", "phishing email": "phishing"}
    )
    out = out.dropna(subset=["label"])
    out = out[out["text"].str.len() > 5]
    text_frames.append(out)
    print("Phishing Email:", len(out), out["label"].value_counts().to_dict())
except Exception as e:
    print("Phishing Email error:", e)

# 3. David-Egea phishing-texts: JSON list with text, phishing
try:
    import json
    data = json.load(open(RAW_TEXT / "phishing_texts.json", encoding="utf-8"))
    rows = []
    for r in data:
        txt = clean_text(r.get("text", ""))
        phish = r.get("phishing", 0)
        if txt and len(txt) > 5:
            rows.append({"text": txt, "label": "phishing" if int(phish) == 1 else "safe"})
    df = pd.DataFrame(rows)
    text_frames.append(df)
    print("David-Egea:", len(df), df["label"].value_counts().to_dict())
except Exception as e:
    print("David-Egea error:", e)

# 4. Indian multilingual scam: text, label, language -> keep Hindi/Kannada/English
try:
    df = pd.read_csv(RAW_TEXT / "scam_ham_india_14_languages.csv")
    df = df[df["language"].isin(["Hindi", "Kannada", "English", "Hinglish"])]
    out = pd.DataFrame()
    out["text"] = df["text"].astype(str).map(clean_text)
    out["label"] = df["label"].astype(str).str.strip().str.lower().map({"ham": "safe", "scam": "scam"})
    out = out.dropna(subset=["label"])
    out = out[out["text"].str.len() > 5]
    text_frames.append(out)
    print("Indian scam (filtered):", len(out), out["label"].value_counts().to_dict())
except Exception as e:
    print("Indian scam error:", e)

# Combine
text_df = pd.concat(text_frames, ignore_index=True)
# Dedup
text_df = text_df.drop_duplicates(subset=["text"]).reset_index(drop=True)
# Balance-ish: downsample majority safe to avoid huge imbalance? Keep all but cap safe at 20000
safe_df = text_df[text_df["label"] == "safe"]
other_df = text_df[text_df["label"] != "safe"]
if len(safe_df) > 20000:
    safe_df = safe_df.sample(n=20000, random_state=42)
text_df = pd.concat([safe_df, other_df], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
text_df["label_encoded"] = text_df["label"].map(LABEL_MAP)
text_df.to_csv(CLEANED_TEXT / "text_dataset.csv", index=False, encoding="utf-8")
print("FINAL TEXT:", len(text_df), text_df["label"].value_counts().to_dict())

# ---------- URL DATASETS ----------
url_frames = []

# 1. PhishTank online-valid: take url column -> phishing
try:
    df = pd.read_csv(RAW_URL / "phishtank_online_valid.csv")
    # sample 5000 phishing URLs to balance
    urls = df["url"].astype(str).dropna().unique()
    sample = pd.Series(urls).sample(n=min(5000, len(urls)), random_state=42)
    out = pd.DataFrame({"url": sample.map(lambda u: u.strip()), "label": "phishing"})
    url_frames.append(out)
    print("PhishTank:", len(out))
except Exception as e:
    print("PhishTank error:", e)

# 2. PhishBenign: url,label (0 benign, 1 phishing)
try:
    df = pd.read_csv(RAW_URL / "phish_benign_urls.csv")
    out = pd.DataFrame()
    out["url"] = df["url"].astype(str).map(lambda u: u.strip())
    out["label"] = df["label"].map({0: "safe", 1: "phishing"})
    out = out.dropna(subset=["label"])
    url_frames.append(out)
    print("PhishBenign:", len(out), out["label"].value_counts().to_dict())
except Exception as e:
    print("PhishBenign error:", e)

url_df = pd.concat(url_frames, ignore_index=True)
url_df = url_df.drop_duplicates(subset=["url"]).reset_index(drop=True)
# Cap safe to balance
safe_u = url_df[url_df["label"] == "safe"]
other_u = url_df[url_df["label"] != "safe"]
if len(safe_u) > 12000:
    safe_u = safe_u.sample(n=12000, random_state=42)
url_df = pd.concat([safe_u, other_u], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
url_df.to_csv(CLEANED_URL / "url_dataset.csv", index=False, encoding="utf-8")
print("FINAL URL:", len(url_df), url_df["label"].value_counts().to_dict())
print("DONE")