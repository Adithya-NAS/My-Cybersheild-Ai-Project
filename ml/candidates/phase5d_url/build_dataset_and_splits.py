"""
Phase 5D.4 + 5D.6 combined — Build candidate dataset and group-based splits.
Cyber Shield AI

Single process; keeps rows in memory so no large file is re-read across process
boundaries. Candidate-only: reads only data/processed/url/url_dataset_full.csv;
writes only under data/candidates/phase5d_url/.

Outputs:
  data/candidates/phase5d_url/url_dataset_phase5d.csv
  data/candidates/phase5d_url/dataset_build_metadata.json
  data/candidates/phase5d_url/dataset_exclusions.csv
  data/candidates/phase5d_url/source_distribution.csv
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
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.candidates.phase5d_url.canonical_url_features import (  # noqa: E402
    FEATURE_ORDER,
    extract_url_features,
    validate_features,
)

SOURCE_CSV = Path("data/processed/url/url_dataset_full.csv")
OUT_DIR = Path("data/candidates/phase5d_url_recovered")
SPLIT_DIR = OUT_DIR / "splits"

OUT_DATASET = OUT_DIR / "url_dataset_phase5d.csv"
OUT_METADATA = OUT_DIR / "dataset_build_metadata.json"
OUT_EXCLUSIONS = OUT_DIR / "dataset_exclusions.csv"
OUT_SOURCE_DIST = OUT_DIR / "source_distribution.csv"

MIN_URL_LENGTH = 3
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42


def _is_excluded(url: str, features: dict) -> tuple[bool, str]:
    if not url or len(url) < MIN_URL_LENGTH:
        return True, "url_too_short_or_empty"
    errs = validate_features(features)
    if errs:
        return True, "; ".join(errs)
    return False, ""


def registrable_domain(url: str) -> str:
    u = url.strip().lower()
    if "://" in u:
        u = u.split("://", 1)[1]
    u = u.split("/", 1)[0]
    u = u.split("?", 1)[0]
    u = u.split("#", 1)[0]
    u = u.split(":", 1)[0]
    labels = [l for l in u.split(".") if l]
    if len(labels) >= 2:
        return ".".join(labels[-2:])
    if labels:
        return labels[0]
    return "__empty__"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Read source --------------------------------------------------
    rows_in = []
    with open(SOURCE_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows_in.append(row)
    total_raw = len(rows_in)

    # ---- Extract features + filter ------------------------------------
    kept_rows = []
    excluded_rows = []
    source_dist = Counter()
    label_dist = Counter()
    feature_sum = {f: 0.0 for f in FEATURE_ORDER}
    feature_count = 0

    for row in rows_in:
        url = (row.get("url") or "").strip()
        label = (row.get("label") or "").strip()
        source = (row.get("source") or "").strip()
        label_encoded = row.get("label_encoded", "").strip()

        features = extract_url_features(url)
        excluded, reason = _is_excluded(url, features)
        source_dist[source] += 1
        label_dist[label] += 1

        if excluded:
            excluded_rows.append(
                {"url": url, "label": label, "label_encoded": label_encoded,
                 "source": source, "exclusion_reason": reason}
            )
            continue

        kept_rows.append(
            {"url": url, "label": label, "label_encoded": label_encoded,
             "source": source, **features}
        )
        for f in FEATURE_ORDER:
            feature_sum[f] += float(features[f])
        feature_count += 1

    # ---- Write candidate dataset --------------------------------------
    data_fieldnames = ["url", "label", "label_encoded", "source"] + FEATURE_ORDER
    with open(OUT_DATASET, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=data_fieldnames)
        writer.writeheader()
        for row in kept_rows:
            writer.writerow(row)

    excl_fieldnames = ["url", "label", "label_encoded", "source", "exclusion_reason"]
    with open(OUT_EXCLUSIONS, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=excl_fieldnames)
        writer.writeheader()
        for row in excluded_rows:
            writer.writerow(row)

    with open(OUT_SOURCE_DIST, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "records_in_source", "kept", "excluded"])
        for source in sorted(source_dist):
            kept = sum(1 for r in kept_rows if r["source"] == source)
            writer.writerow([source, source_dist[source], kept, source_dist[source] - kept])

    feature_means = {f: round(feature_sum[f] / feature_count, 6) for f in FEATURE_ORDER} if feature_count else {}
    with open(OUT_METADATA, "w", encoding="utf-8") as f:
        json.dump({
            "phase": "5D.4",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_file": str(SOURCE_CSV),
            "total_raw_records": total_raw,
            "kept_records": len(kept_rows),
            "excluded_records": len(excluded_rows),
            "kept_distribution": dict(label_dist),
            "excluded_distribution": dict(Counter(r["label"] for r in excluded_rows)),
            "feature_order": FEATURE_ORDER,
            "num_features": len(FEATURE_ORDER),
            "feature_means": feature_means,
            "min_url_length": MIN_URL_LENGTH,
            "canonical_extractor": "ml/candidates/phase5d_url/canonical_url_features.py",
            "label_map": {"safe": 0, "spam": 1, "phishing": 2, "scam": 3},
            "notes": "Candidate-only dataset for Phase 5D. No production code or data modified.",
        }, f, indent=2)

    # ---- 5D.6: group-based splits (in memory) -------------------------
    # Stratified by each group's dominant label so the 21.85:1 class imbalance
    # cannot dump the minority (safe) class into a single split. Groups are
    # never split across splits; allocation is deterministic given SEED.
    groups = defaultdict(list)
    for row in kept_rows:
        groups[registrable_domain(row["url"])].append(row)

    def group_label(rows_):
        labels = Counter(r["label"] for r in rows_)
        return labels.most_common(1)[0][0]

    strata = defaultdict(list)
    for dom, rows_ in groups.items():
        strata[group_label(rows_)].append((dom, rows_))

    def allocate(items, ratios):
        """Split items into ratios by count, keeping >=1 group in each split."""
        n = len(items)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        n_test = n - n_train - n_val
        if n >= 3:
            if n_train == 0:
                n_train = 1
            if n_val == 0:
                n_val = 1
            if n_test == 0:
                n_test = 1
                if n_train > 1:
                    n_train -= 1
                if n_val > 1:
                    n_val -= 1
        elif n == 2:
            n_train, n_val, n_test = 1, 1, 0
        return items[:n_train], items[n_train:n_train + n_val], items[n_train + n_val:]

    n_groups = len(groups)
    train_groups, val_groups, test_groups = [], [], []
    for dominant in sorted(strata):
        items = strata[dominant]
        random.Random(SEED).shuffle(items)
        tr, va, te = allocate(items, (TRAIN_RATIO, VAL_RATIO, TEST_RATIO))
        train_groups.extend(tr)
        val_groups.extend(va)
        test_groups.extend(te)

    def flatten(gs):
        out = []
        for _, rows_ in gs:
            out.extend(rows_)
        return out

    train_rows = flatten(train_groups)
    val_rows = flatten(val_groups)
    test_rows = flatten(test_groups)

    fieldnames = list(kept_rows[0].keys())

    def write_csv(path, rows_):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows_:
                writer.writerow(row)

    write_csv(SPLIT_DIR / "url_train.csv", train_rows)
    write_csv(SPLIT_DIR / "url_val.csv", val_rows)
    write_csv(SPLIT_DIR / "url_test.csv", test_rows)

    def dist(rows_):
        return dict(Counter(r["label"] for r in rows_))

    def src_dist(rows_):
        return dict(Counter(r["source"] for r in rows_))

    train_doms = set(d for d, _ in train_groups)
    val_doms = set(d for d, _ in val_groups)
    test_doms = set(d for d, _ in test_groups)

    split_info = {
        "phase": "5D.6",
        "seed": SEED,
        "total_records": len(kept_rows),
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "grouping": "registrable_domain (last 2 hostname labels)",
        "num_groups": n_groups,
        "strata_sizes": {d: len(v) for d, v in sorted(strata.items())},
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
            "train_val_groups_disjoint": len(train_doms & val_doms) == 0,
            "train_test_groups_disjoint": len(train_doms & test_doms) == 0,
            "val_test_groups_disjoint": len(val_doms & test_doms) == 0,
        },
        "notes": "Candidate-only splits. No production code or model modified.",
    }
    with open(SPLIT_DIR / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    print(f"total_raw={total_raw} kept={len(kept_rows)} excluded={len(excluded_rows)}")
    print(f"labels={dict(label_dist)} sources={dict(source_dist)}")
    print(f"groups={n_groups} train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")
    print(f"strata={split_info['strata_sizes']}")
    print(f"train labels={dist(train_rows)}")
    print(f"val labels={dist(val_rows)}")
    print(f"test labels={dist(test_rows)}")
    print(f"group_integrity={split_info['group_integrity']}")
    print(f"wrote {OUT_DATASET}")
    print(f"wrote split files in {SPLIT_DIR}")


if __name__ == "__main__":
    main()
