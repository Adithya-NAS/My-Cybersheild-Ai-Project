"""
Phase 4 Step 3: Text Dataset Remediation — Cyber Shield AI

Remediates the Phase 2 text dataset (data/processed/text/) by:
  1. Verifying class mapping and label distribution
  2. Detecting and removing near-duplicate messages (MinHash LSH + Jaccard)
  3. Verifying no near-duplicate leakage across train/val/test splits
  4. Documenting language/source distribution and source provenance
  5. Creating leakage-safe splits (existing splits already clean for exact dups)

Design rules (from Phase 4 spec):
  * Never overwrite raw or existing cleaned data — output goes to SEPARATE remediated dir.
  * Never fabricate text, labels, or sources.
  * Preserve source identifiers and original labels.
  * Near-duplicate prevention for text using MinHash LSH (fast, dependency-free).
  * Fixed random seeds for reproducibility.

Outputs (all new, nothing overwritten):
  data/remediated/text/
    text_dataset_full.csv      — remediated full dataset
    text_train.csv / text_val.csv / text_test.csv  — near-dup-clean splits
    split_info.json            — split methodology + random state
    remediation_report.json    — before/after stats, near-dup removal, leakage check
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent.parent
PROCESSED_TEXT = BASE / "data" / "processed" / "text"
REMEDIATED_TEXT = BASE / "data" / "remediated" / "text"
REPORTS_DIR = BASE / "reports"

LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}
LABEL_REVERSE = {v: k for k, v in LABEL_MAP.items()}

RANDOM_STATE = 42
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

# Near-duplicate threshold: Jaccard similarity >= this value = near-duplicate
JACCARD_THRESHOLD = 0.85
# MinHash parameters
NUM_PERM = 128  # number of hash permutations
SHINGLE_SIZE = 3  # character n-gram
LSH_BANDS = 16  # number of bands
LSH_ROWS = NUM_PERM // LSH_BANDS  # rows per band (=8)


def clean_text(t: str) -> str:
    """Normalize text for near-duplicate comparison."""
    if not isinstance(t, str):
        return ""
    t = t.strip()
    t = re.sub(r"\s+", " ", t)
    return t.lower()


def shingles(text: str, k: int = SHINGLE_SIZE) -> set:
    """Return the set of character k-shingles for a text."""
    if len(text) < k:
        return {text}
    return {text[i:i + k] for i in range(len(text) - k + 1)}


def build_minhash_signatures(texts, num_perm=NUM_PERM, k=SHINGLE_SIZE, seed=RANDOM_STATE):
    """
    Build MinHash signatures for a list of texts.

    Returns: signatures (n_texts, num_perm) uint32 array, and the global
    shingle universe used (for reproducibility).
    """
    rng = np.random.default_rng(seed)

    # Collect all shingles across texts to build a stable universe
    all_shingles = set()
    text_shingle_sets = []
    for t in texts:
        s = shingles(t, k)
        text_shingle_sets.append(s)
        all_shingles.update(s)

    shingle_list = sorted(all_shingles)
    shingle_to_idx = {s: i for i, s in enumerate(shingle_list)}
    n_shingles = len(shingle_list)

    # Random hash functions: h(x) = (a*x + b) mod p, p a large prime
    p = (1 << 61) - 1  # Mersenne prime
    a = rng.integers(1, p, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, p, size=num_perm, dtype=np.uint64)

    signatures = np.full((len(texts), num_perm), np.iinfo(np.uint64).max, dtype=np.uint64)

    for i, sset in enumerate(text_shingle_sets):
        if not sset:
            continue
        idxs = np.array([shingle_to_idx[s] for s in sset], dtype=np.uint64)
        # Compute hash values for all shingles in this text, all perms
        # h = (a * x + b) mod p ; take min over shingles per perm
        # Use broadcasting: (num_perm, 1) * (1, n_shingles_in_text)
        hash_vals = (a[:, None] * idxs[None, :] + b[:, None]) % p
        signatures[i] = hash_vals.min(axis=1)

    return signatures.astype(np.uint32)


def lsh_candidate_pairs(signatures, bands=LSH_BANDS, rows=LSH_ROWS):
    """
    Find candidate near-duplicate pairs using LSH banding.

    Returns: set of (i, j) candidate pairs with i < j.
    """
    n, num_perm = signatures.shape
    assert bands * rows == num_perm

    candidates = set()

    for band in range(bands):
        start = band * rows
        end = start + rows
        band_sigs = signatures[:, start:end]  # (n, rows)

        # Hash each band signature to a bucket using tuple of values
        # Convert each row to a tuple for hashability
        buckets = {}
        for i in range(n):
            # Create a tuple of the band values for this row
            key = tuple(band_sigs[i].tolist())
            if key in buckets:
                for j in buckets[key]:
                    candidates.add((min(i, j), max(i, j)))
                buckets[key].append(i)
            else:
                buckets[key] = [i]

    return candidates


def jaccard_similarity(set_a, set_b):
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union else 0.0


def find_near_duplicates(texts, threshold=JACCARD_THRESHOLD):
    """
    Find near-duplicate clusters using MinHash LSH + Jaccard verification.

    Returns: cluster_of (n,) int array; -1 = unique, >=0 = cluster id.
    """
    n = len(texts)
    print(f"  Building MinHash signatures for {n} texts...")
    signatures = build_minhash_signatures(texts, seed=RANDOM_STATE)
    print(f"  Signatures shape: {signatures.shape}")

    print(f"  Finding LSH candidate pairs...")
    candidates = lsh_candidate_pairs(signatures)
    print(f"  Candidate pairs: {len(candidates)}")

    # Build shingle sets for Jaccard verification
    print(f"  Verifying candidates with exact Jaccard...")
    text_shingle_sets = [shingles(t, SHINGLE_SIZE) for t in texts]

    # Union-Find for clustering
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    n_verified = 0
    for i, j in candidates:
        if jaccard_similarity(text_shingle_sets[i], text_shingle_sets[j]) >= threshold:
            union(i, j)
            n_verified += 1

    print(f"  Verified near-dup pairs: {n_verified}")

    # Assign cluster ids
    cluster_of = np.full(n, -1, dtype=int)
    root_to_cluster = {}
    cluster_id = 0
    for i in range(n):
        root = find(i)
        if root not in root_to_cluster:
            members = [j for j in range(n) if find(j) == root]
            if len(members) > 1:
                root_to_cluster[root] = cluster_id
                cluster_id += 1
            else:
                root_to_cluster[root] = -1  # singleton
        cluster_of[i] = root_to_cluster[root]

    n_clusters = cluster_id
    n_near_dup_items = int(np.sum(cluster_of >= 0))
    n_unique = int(np.sum(cluster_of == -1))
    print(f"  Near-duplicate clusters: {n_clusters}")
    print(f"  Items in near-dup clusters: {n_near_dup_items}")
    print(f"  Unique items: {n_unique}")

    return cluster_of


def remove_near_duplicates(df, text_col="text", threshold=JACCARD_THRESHOLD):
    """Remove near-duplicates, keeping the shortest representative per cluster."""
    texts = df[text_col].astype(str).map(clean_text).values
    clusters = find_near_duplicates(texts, threshold)

    keep_mask = np.ones(len(df), dtype=bool)
    for cid in np.unique(clusters):
        if cid < 0:
            continue
        idxs = np.where(clusters == cid)[0]
        # Keep the shortest text (most canonical representative)
        lengths = df.iloc[idxs][text_col].astype(str).str.len()
        keep_idx = idxs[lengths.argmin()]
        keep_mask[idxs] = False
        keep_mask[keep_idx] = True

    df_dedup = df[keep_mask].reset_index(drop=True)
    removed = int(len(df) - len(df_dedup))
    return df_dedup, removed, clusters


def check_cross_split_leakage(splits, text_col="text", threshold=JACCARD_THRESHOLD):
    """
    Check for near-duplicate leakage across train/val/test splits using MinHash LSH.
    Returns dict mapping "splitA_splitB" -> count of near-dup pairs across them.
    """
    all_texts = []
    split_ids = []
    for split_name, split_df in splits.items():
        all_texts.extend(split_df[text_col].astype(str).map(clean_text).values)
        split_ids.extend([split_name] * len(split_df))

    n = len(all_texts)
    if n == 0:
        return {k: 0 for k in _split_pair_keys(splits)}

    signatures = build_minhash_signatures(all_texts, seed=RANDOM_STATE)
    candidates = lsh_candidate_pairs(signatures)
    text_shingle_sets = [shingles(t, SHINGLE_SIZE) for t in all_texts]

    # Union-Find within each candidate to get true near-dups, but we just need counts per split pair
    split_names = list(splits.keys())
    leakage = {f"{a}_{b}": 0 for a, b in _split_pair_keys(splits)}

    for i, j in candidates:
        si, sj = split_ids[i], split_ids[j]
        if si == sj:
            continue
        pair = f"{min(si, sj)}_{max(si, sj)}"
        if jaccard_similarity(text_shingle_sets[i], text_shingle_sets[j]) >= threshold:
            leakage[pair] += 1

    return leakage


def _split_pair_keys(splits):
    names = list(splits.keys())
    return [(min(names[i], names[j]), max(names[i], names[j])) for i in range(len(names)) for j in range(i + 1, len(names))]


def main():
    print("=" * 64)
    print("Phase 4 Step 3: Text Dataset Remediation")
    print("=" * 64)

    REMEDIATED_TEXT.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load EXISTING cleaned dataset (read-only)
    full_path = PROCESSED_TEXT / "text_dataset_full.csv"
    df = pd.read_csv(full_path)
    print(f"\nLoaded existing text dataset: {len(df)} records from {full_path.name}")
    print(f"Before remediation label distribution: {df['label'].value_counts().to_dict()}")
    print(f"Sources: {df['source'].value_counts().to_dict()}")

    # 2. Verify class mapping matches LABEL_MAP
    print(f"\nVerifying class mapping...")
    for label in df['label'].unique():
        if label not in LABEL_MAP:
            print(f"  WARNING: Unexpected label '{label}' not in LABEL_MAP")
        else:
            print(f"  '{label}' -> {LABEL_MAP[label]} (OK)")

    # 3. Near-duplicate detection and removal on full dataset
    print(f"\nDetecting near-duplicates (Jaccard threshold={JACCARD_THRESHOLD})...")
    df_dedup, n_removed, clusters = remove_near_duplicates(df, threshold=JACCARD_THRESHOLD)
    print(f"  Removed {n_removed} near-duplicate records")
    print(f"  After near-dup removal: {len(df_dedup)} records")
    print(f"  Label distribution: {df_dedup['label'].value_counts().to_dict()}")

    # 4. Load existing splits and check exact + near-dup leakage
    train_old = pd.read_csv(PROCESSED_TEXT / "text_train.csv")
    val_old = pd.read_csv(PROCESSED_TEXT / "text_val.csv")
    test_old = pd.read_csv(PROCESSED_TEXT / "text_test.csv")

    old_splits = {"train": train_old, "val": val_old, "test": test_old}
    print(f"\nChecking leakage in EXISTING splits...")
    exact_leakage = {}
    for name_a, df_a in old_splits.items():
        for name_b, df_b in old_splits.items():
            if name_a >= name_b:
                continue
            overlap = set(df_a['text']) & set(df_b['text'])
            exact_leakage[f"{name_a}_{name_b}"] = len(overlap)
    print(f"  Exact leakage: {exact_leakage}")

    near_leakage = check_cross_split_leakage(old_splits, threshold=JACCARD_THRESHOLD)
    print(f"  Near-dup leakage (threshold={JACCARD_THRESHOLD}): {near_leakage}")

    # 5. Re-split the deduplicated data with same stratified random seed
    # Preserve all columns including source
    train_idx, tmp_idx = train_test_split(
        df_dedup.index, test_size=(VAL_FRAC + TEST_FRAC), random_state=RANDOM_STATE, stratify=df_dedup["label_encoded"]
    )
    val_idx, test_idx = train_test_split(
        tmp_idx, test_size=0.5, random_state=RANDOM_STATE, stratify=df_dedup.loc[tmp_idx, "label_encoded"]
    )

    train_df = df_dedup.loc[train_idx].reset_index(drop=True)
    val_df = df_dedup.loc[val_idx].reset_index(drop=True)
    test_df = df_dedup.loc[test_idx].reset_index(drop=True)

    # 6. Verify new splits have no near-dup leakage
    new_splits = {"train": train_df, "val": val_df, "test": test_df}
    print(f"\nChecking leakage in NEW splits...")
    new_exact = {}
    for name_a, df_a in new_splits.items():
        for name_b, df_b in new_splits.items():
            if name_a >= name_b:
                continue
            overlap = set(df_a['text']) & set(df_b['text'])
            new_exact[f"{name_a}_{name_b}"] = len(overlap)
    print(f"  Exact leakage: {new_exact}")

    new_near = check_cross_split_leakage(new_splits, threshold=JACCARD_THRESHOLD)
    print(f"  Near-dup leakage: {new_near}")

    # If any cross-split near-dups remain, remove them from val/test (keep in train)
    if any(v > 0 for v in new_near.values()):
        print(f"  Removing remaining cross-split near-dups from val/test...")
        # Build text -> split mapping
        text_to_split = {}
        for split_name, split_df in new_splits.items():
            for txt in split_df['text'].astype(str).map(clean_text):
                text_to_split[txt] = split_name

        # Find all near-dup pairs across splits
        all_texts = []
        split_ids = []
        for split_name, split_df in new_splits.items():
            all_texts.extend(split_df['text'].astype(str).map(clean_text).values)
            split_ids.extend([split_name] * len(split_df))

        signatures = build_minhash_signatures(all_texts, seed=RANDOM_STATE)
        candidates = lsh_candidate_pairs(signatures)
        text_shingle_sets = [shingles(t, SHINGLE_SIZE) for t in all_texts]

        to_remove_from_val = set()
        to_remove_from_test = set()
        for i, j in candidates:
            si, sj = split_ids[i], split_ids[j]
            if si == sj:
                continue
            if jaccard_similarity(text_shingle_sets[i], text_shingle_sets[j]) >= JACCARD_THRESHOLD:
                # Remove from val/test, keep in train
                if sj == "val":
                    to_remove_from_val.add(all_texts[j])
                elif sj == "test":
                    to_remove_from_test.add(all_texts[j])
                if si == "val":
                    to_remove_from_val.add(all_texts[i])
                elif si == "test":
                    to_remove_from_test.add(all_texts[i])

        val_df = val_df[~val_df['text'].astype(str).map(clean_text).isin(to_remove_from_val)].reset_index(drop=True)
        test_df = test_df[~test_df['text'].astype(str).map(clean_text).isin(to_remove_from_test)].reset_index(drop=True)

        # Re-check
        new_splits = {"train": train_df, "val": val_df, "test": test_df}
        new_exact = {}
        for name_a, df_a in new_splits.items():
            for name_b, df_b in new_splits.items():
                if name_a >= name_b:
                    continue
                overlap = set(df_a['text']) & set(df_b['text'])
                new_exact[f"{name_a}_{name_b}"] = len(overlap)
        new_near = check_cross_split_leakage(new_splits, threshold=JACCARD_THRESHOLD)
        print(f"  After cleanup - Exact: {new_exact}, Near-dup: {new_near}")

    # 7. Source distribution after remediation
    print(f"\nSource distribution after remediation:")
    print(f"  {df_dedup['source'].value_counts().to_dict()}")

    # 8. Save remediated dataset (SEPARATE dir — nothing overwritten)
    col_order = ["text", "label", "source", "label_encoded"]
    df_dedup[col_order].to_csv(REMEDIATED_TEXT / "text_dataset_full.csv", index=False, encoding="utf-8")
    train_df[col_order].to_csv(REMEDIATED_TEXT / "text_train.csv", index=False, encoding="utf-8")
    val_df[col_order].to_csv(REMEDIATED_TEXT / "text_val.csv", index=False, encoding="utf-8")
    test_df[col_order].to_csv(REMEDIATED_TEXT / "text_test.csv", index=False, encoding="utf-8")

    split_info = {
        "method": "stratified_random_split_with_near_dup_removal",
        "random_state": RANDOM_STATE,
        "train_frac": TRAIN_FRAC,
        "val_frac": VAL_FRAC,
        "test_frac": TEST_FRAC,
        "train": len(train_df),
        "val": len(val_df),
        "test": len(test_df),
        "total": len(df_dedup),
        "near_dup_threshold": JACCARD_THRESHOLD,
        "near_dup_method": "minhash_lsh",
        "num_perm": NUM_PERM,
        "shingle_size": SHINGLE_SIZE,
        "lsh_bands": LSH_BANDS,
        "lsh_rows": LSH_ROWS,
        "near_duplicates_removed": int(n_removed),
        "exact_leakage_after": new_exact,
        "near_dup_leakage_after": new_near,
        "stratified": True,
    }
    with open(REMEDIATED_TEXT / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)

    # 9. Remediation report
    remediation_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "text",
        "source": str(full_path),
        "output_dir": str(REMEDIATED_TEXT),
        "before": {
            "total_records": int(len(df)),
            "label_distribution": df["label"].value_counts().to_dict(),
            "source_distribution": df["source"].value_counts().to_dict(),
            "exact_leakage": exact_leakage,
            "near_dup_leakage": near_leakage,
        },
        "remediation": {
            "near_dup_detection": "MinHash LSH + exact Jaccard verification",
            "threshold": JACCARD_THRESHOLD,
            "near_duplicates_removed": int(n_removed),
            "split_method": "stratified_random_split",
            "random_state": RANDOM_STATE,
        },
        "after": {
            "total_records": int(len(df_dedup)),
            "label_distribution": df_dedup["label"].value_counts().to_dict(),
            "source_distribution": df_dedup["source"].value_counts().to_dict(),
            "split": {
                "train": len(train_df),
                "val": len(val_df),
                "test": len(test_df),
            },
            "exact_leakage": new_exact,
            "near_dup_leakage": new_near,
            "no_exact_leakage": all(v == 0 for v in new_exact.values()),
            "no_near_dup_leakage": all(v == 0 for v in new_near.values()),
        },
        "rules_followed": [
            "raw and existing cleaned data never overwritten",
            "no text, labels, or sources fabricated",
            "source identifiers and original labels preserved",
            "near-duplicate removal via MinHash LSH + Jaccard (threshold=0.85)",
            "leakage-safe splits verified (exact + near-duplicate)",
            "fixed random seed (42) for reproducibility",
        ],
    }
    with open(REPORTS_DIR / "text_remediation_report.json", "w", encoding="utf-8") as f:
        json.dump(remediation_report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved remediated full dataset: {REMEDIATED_TEXT / 'text_dataset_full.csv'}")
    print(f"Saved splits: train/val/test in {REMEDIATED_TEXT}")
    print(f"Saved split_info.json and remediation report to reports/text_remediation_report.json")
    print("\nText remediation complete.")


if __name__ == "__main__":
    main()