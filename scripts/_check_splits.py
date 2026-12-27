"""Read-only dataset composition check for the phase6_8 prepared URL splits.

Prints row/label/source counts and exact train/test URL overlap so we can
understand whether validation and test differ in composition before choosing
the next feature set. Does NOT evaluate any model and does NOT tune anything.
"""

from pathlib import Path

import pandas as pd

BASE = Path(r"D:\my-app")
PREP = BASE / "data" / "processed" / "phase6_8_training_ready" / "url"

USECOLS = ["url", "label"] + (["source"] if False else [])


def load(split: str) -> pd.DataFrame:
    path = PREP / f"url_{split}.csv"
    head = pd.read_csv(path, nrows=0)
    cols = [c for c in ("url", "label", "source", "norm_url") if c in head.columns]
    return pd.read_csv(path, usecols=cols)


def is_safe(val) -> bool:
    return str(val).strip().lower() == "safe"


for split in ("train", "val", "test"):
    df = load(split)
    print("=" * 70)
    print(split, "rows=", len(df))
    print("  label counts:", df["label"].value_counts().to_dict())
    if "source" in df.columns:
        print("  source counts:", df["source"].value_counts().head(15).to_dict())
        safe = df[df["label"].apply(is_safe)]
        print("  SAFE source counts:", safe["source"].value_counts().head(15).to_dict())
    print("  unique urls:", int(df["url"].nunique()))

tr = load("train")
te = load("test")
tr_urls = set(tr["url"].astype(str))
te_urls = te["url"].astype(str)
overlap = int(te_urls.isin(tr_urls).sum())
print("=" * 70)
print("test URLs exactly present in train:", overlap, "of", len(te_urls))
print("unique test URLs:", int(te_urls.nunique()))
