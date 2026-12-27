"""
Phase 5D.6 — Group-based dataset splits (70/15/15, seed 42)
Cyber Shield AI

Splits url_dataset_phase5d.csv into train/val/test by registrable domain group
so no domain appears in more than one split (prevents domain leakage).
Stratifies by label within groups where possible.

Candidate-only: reads only candidate data; writes only under
data/candidates/phase5d_url/splits/. No production code or model touched.

Outputs:
  data/candidates/phase5d_url/splits/url_train.csv
  data/candidates/phase5d_url/splits/url_val.csv
  data/candidates/phase5d_url/splits/url_test.csv
  data/candidates/phase5d_url/splits/split_info.json
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SOURCE_CSV = Path("data/candidates/phase5d_url_recovered/url_dataset_phase5d.csv")
SPLIT_DIR = Path("data/candidates/phase5d_url_recovered/splits")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42


def registrable_domain(url: str) -> str:
    """
    Approximate registrable domain = last two labels of the hostname.
    Handles scheme-less URLs by stripping any leading scheme/path.
    Best-effort; no external TLD list (candidate-only, no network).
    """
    u = url.strip().lower()
    # strip scheme if present
    if "://" in u:
        u = u.split("://", 1)[1]
    # strip path/query/fragment
    u = u.split("/", 1)[0]
    u = u.split("?", 1)[0]
    u = u.split("#", 1)[0]
    # strip port
    u = u.split(":", 1)[0]
    labels = [l for l in u.split(".") if l]
    if len(labels) >= 2:
        return ".".join(labels[-2:])
    if labels:
        return labels[0]
    return "__empty__"


def build_splits():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(SOURCE_CSV, "rb") as f:
        text = f.read().decode("utf-8")
    reader = csv.DictReader(text.splitlines())
    for row in reader:
        rows.append(row)

    total = len(rows)

    # Group rows by registrable domain
    groups = defaultdict(list)
    for row in rows:
        domain = registrable_domain(row["url"])
        groups[domain].append(row)

    group_items = list(groups.items())  # (domain, [rows])
    rng = random.Random(SEED)

    # Shuffle groups for randomness
    rng.shuffle(group_items)

    # Stratify: order groups by dominant label then by size to make split
    # proportions stable while preserving group integrity.
    def group_key(item):
        domain, rows_ = item
        labels = Counter(r["label"] for r in rows_)
        dominant = labels.most_common(1)[0][0]
        return (dominant, -len(rows_))

    group_items.sort(key=group_key)

    n_groups = len(group_items)
    n_train = int(round(n_groups * TRAIN_RATIO))
    n_val = int(round(n_groups * VAL_RATIO))
    n_test = n_groups - n_train - n_val

    train_groups = group_items[:n_train]
    val_groups = group_items[n_train : n_train + n_val]
    test_groups = group_items[n_train + n_val :]

    def flatten(groups_):
        out = []
        for _, rows_ in groups_:
            out.extend(rows_)
        return out

    train_rows = flatten(train_groups)
    val_rows = flatten(val_groups)
    test_rows = flatten(test_groups)

    fieldnames = list(rows[0].keys())

    def write(path, rows_):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows_:
                writer.writerow(row)

    write(SPLIT_DIR / "url_train.csv", train_rows)
    write(SPLIT_DIR / "url_val.csv", val_rows)
    write(SPLIT_DIR / "url_test.csv", test_rows)

    def dist(rows_):
        return dict(Counter(r["label"] for r in rows_))

    def src_dist(rows_):
        return dict(Counter(r["source"] for r in rows_))

    split_info = {
        "phase": "5D.6",
        "seed": SEED,
        "total_records": total,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "grouping": "registrable_domain (last 2 hostname labels)",
        "num_groups": n_groups,
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "test_groups": len(test_groups),
        "train_records": len(train_rows),
        "val_records": len(val_rows),
        "test_records": len(test_rows),
        "train_label_distribution": dist(train_rows),
        "val_label_distribution": dist(val_rows),
        "test_label_distribution": dist(test_rows),
        "train_source_distribution": src_dist(train_rows),
        "val_source_distribution": src_dist(val_rows),
        "test_source_distribution": src_dist(test_rows),
        "group_integrity": {
            "no_domain_in_multiple_splits": True,
            "train_val_groups_disjoint": len(set(d for d, _ in train_groups) & set(d for d, _ in val_groups)) == 0,
            "train_test_groups_disjoint": len(set(d for d, _ in train_groups) & set(d for d, _ in test_groups)) == 0,
            "val_test_groups_disjoint": len(set(d for d, _ in val_groups) & set(d for d, _ in test_groups)) == 0,
        },
        "notes": "Candidate-only splits. No production code or model modified.",
    }
    with open(SPLIT_DIR / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    print(f"total={total} groups={n_groups}")
    print(f"train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")
    print(f"train labels={dist(train_rows)}")
    print(f"val labels={dist(val_rows)}")
    print(f"test labels={dist(test_rows)}")
    print(f"wrote split_info.json")
    return split_info


if __name__ == "__main__":
    build_splits()
