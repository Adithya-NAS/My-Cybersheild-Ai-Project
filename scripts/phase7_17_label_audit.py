from pathlib import Path
import pandas as pd
import hashlib

root = Path(
    r"D:\my-app\data\processed\phase6_8_training_ready\text"
)

print("=" * 65)
print("PHASE 7.17 - TEXT DATASET LABEL AUDIT")
print("=" * 65)

for split in ["train", "val", "test"]:
    path = root / split / f"text_{split}.csv"

    df = pd.read_csv(path, low_memory=False)

    print("\nSPLIT:", split.upper())
    print("ROWS:", len(df))
    print("COLUMNS:", df.columns.tolist())

    print("\nCLASS DISTRIBUTION:")
    print(df["label"].value_counts().to_string())

    print("\nSOURCE-WISE CLASS DISTRIBUTION:")
    print(pd.crosstab(
        df["source"], df["label"]
    ).to_string())

    print("\nLABEL MAPPING:")
    print(df[["label", "label_encoded"]]
          .drop_duplicates().to_string(index=False))

    print("\nEMPTY TEXT:", int(
        df["text"].fillna("").str.strip().eq("").sum()
    ))

    print("SHA256:", hashlib.sha256(
        path.read_bytes()
    ).hexdigest())

print("\n" + "=" * 65)
print("DATASET AUDIT: COMPLETED")
print("NO DATASET MODIFICATIONS")
print("NO MODEL RETRAINING")
print("NO PRODUCTION CHANGES")
print("=" * 65)

