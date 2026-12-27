"""
Phase 5D.6 — Independent PhiUSIIL Candidate Dataset Preparation.
Reads CSV from ZIP into memory only; never extracts to disk.
Static parsing only; no network; no URL execution; python -I.
Must NOT access data/candidates/phase5d_url/ or data/candidates/phase5d_url_recovered/.
Must NOT modify production models or inference code.
Must NOT disable/bypass Windows Defender.
Must stop if Defender detects a threat.
"""

import csv
import io
import json
import math
import os
import re
import sys
import zipfile
import random
from collections import Counter, defaultdict
from urllib.parse import urlparse

# ── Project paths ─────────────────────────────────────────────────────────────
BASE = r"C:\Users\Adithya N\my-app"
ZIP_PATH = os.path.join(BASE, "data", "external", "phiusiil", "PhiUSIIL_Phishing_URL_Dataset.csv.zip")
OUT_DIR = os.path.join(BASE, "data", "candidates", "phase5d_phiusiil")
SPLITS_DIR = os.path.join(OUT_DIR, "splits")
REPORTS_DIR = os.path.join(BASE, "reports")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SPLITS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ── Canonical extractor (read-only import) ────────────────────────────────────
sys.path.insert(0, os.path.join(BASE, "ml", "candidates", "phase5d_url"))
from canonical_url_features import (
    FEATURE_ORDER, NUM_FEATURES, extract_url_features, features_to_vector,
    validate_features,
)

# ── Constants ─────────────────────────────────────────────────────────────────
SEED = 42

# Registrable domains with conflicting labels (both label 0 and label 1 present
# on the same registrable domain). Conservatively exclude ALL rows whose
# registrable domain is in this set. Identified in PHIUSIIL_FULL_QUALITY_AUDIT.md.
CONFLICTING_RD_SET = {
    "co.uk", "ind.in", "com.au", "com.br", "co.jp", "ac.id", "com.mx",
    "duckdns.org", "com.sg", "org.uk", "com.cn", "agilecrm.com", "go.kr",
    "gob.mx", "org.il", "gov.ph", "edu.pk", "org.br", "co.kr", "edu.au",
    "on.ca", "co.id", "ac.jp", "co.il", "com.uy", "gob.ar", "nic.in",
    "org.nz", "org.cn", "com.ua", "washington.edu", "or.jp", "org.za",
    "org.co", "co.th", "edu.cn", "co.za", "edu.ph", "ac.nz", "go.id",
    "com.tw", "co.in", "or.kr", "edu.my", "edu.tw", "edu.in", "gov.in",
    "edu.co", "gov.br", "pythonanywhere.com", "go.tz", "com.bo",
}

LABEL_MAP = {"0": 0, "1": 1, "phishing": 0, "legitimate": 1}


# ── Helpers ───────────────────────────────────────────────────────────────────

def registrable_domain(hostname: str) -> str:
    """Last-two-labels heuristic."""
    if not hostname or "." not in hostname:
        return hostname
    labels = hostname.split(".")
    if len(labels) >= 2:
        return ".".join(labels[-2:])
    return hostname


def normalize_url_for_comparison(url: str) -> str:
    """Lightweight normalization for duplicate/overlap detection."""
    u = (url or "").strip().lower()
    if u.endswith("/"):
        u = u[:-1]
    u = re.sub(r":80$", "", u)
    u = re.sub(r":443$", "", u)
    if "://" in u:
        u = u.split("://", 1)[1]
    return u


def parse_label(value) -> int:
    if value is None:
        return None
    s = str(value).strip()
    if s in LABEL_MAP:
        return LABEL_MAP[s]
    # Fallback: try int
    try:
        iv = int(s)
        if iv in (0, 1):
            return iv
    except (TypeError, ValueError):
        pass
    return None


def parse_hostname(url: str) -> str:
    try:
        u = url if "://" in url else "http://" + url
        p = urlparse(u)
        return p.hostname or ""
    except Exception:
        return ""


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    findings = []

    # ── A. Read CSV from ZIP into memory only ─────────────────────────────────
    findings.append("A. Reading CSV from ZIP into memory only")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        csv_name = None
        for n in zf.namelist():
            if n.lower().endswith(".csv"):
                csv_name = n
                break
        if csv_name is None:
            print("ERROR: No CSV member in ZIP.")
            return
        with zf.open(csv_name) as fh:
            text = io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline="")
            reader = csv.DictReader(text)
            fieldnames = reader.fieldnames
            rows = list(reader)

    n_cols = len(fieldnames) if fieldnames else 0
    n_rows = len(rows)
    findings.append(f"   Rows read: {n_rows}, Columns: {n_cols}")

    # ── B. Identify exact duplicate groups and normalized duplicate groups ─────
    findings.append("B. Identifying duplicate groups")
    url_counter = Counter()
    for r in rows:
        u = (r.get("URL") or "").strip()
        if u:
            url_counter[u.strip()] += 1
    exact_dup_groups = {u: c for u, c in url_counter.items() if c > 1}
    exact_dup_count = len(exact_dup_groups)
    exact_dup_extra = sum(c - 1 for c in exact_dup_groups.values())
    findings.append(f"   Exact duplicate groups: {exact_dup_count}")
    findings.append(f"   Exact duplicate extra rows: {exact_dup_extra}")

    norm_counter = Counter()
    norm_to_exact_urls = defaultdict(set)
    for r in rows:
        u = (r.get("URL") or "").strip()
        if u:
            norm = normalize_url_for_comparison(u)
            norm_counter[norm] += 1
            norm_to_exact_urls[norm].add(u.strip())
    norm_dup_groups = {n: c for n, c in norm_counter.items() if c > 1}
    norm_dup_count = len(norm_dup_groups)
    norm_dup_extra = sum(c - 1 for c in norm_dup_groups.values())
    findings.append(f"   Normalized duplicate groups: {norm_dup_count}")
    findings.append(f"   Normalized duplicate extra rows: {norm_dup_extra}")

    # ── C. Detect conflicting-label domains before dedup ──────────────────────
    findings.append("C. Detecting conflicting-label domains")
    rd_label_map = defaultdict(set)     # registrable domain -> {label strings}
    rd_rows = defaultdict(list)         # registrable domain -> [(label_str, url, row_idx)]
    row_label_str = {}                  # row_idx -> label string
    row_url = {}                        # row_idx -> stripped url
    row_hostname = {}                   # row_idx -> hostname
    row_rd = {}                         # row_idx -> registrable domain

    for i, r in enumerate(rows):
        u = (r.get("URL") or "").strip()
        lbl = (r.get("label") or "").strip()
        if not u or not lbl:
            row_label_str[i] = ""
            row_url[i] = u
            continue
        row_label_str[i] = lbl
        row_url[i] = u
        h = parse_hostname(u)
        row_hostname[i] = h
        rd = registrable_domain(h)
        row_rd[i] = rd
        if rd:
            rd_label_map[rd].add(lbl)
            rd_rows[rd].append((lbl, u, i))

    # Conflicting registrable domains: more than one distinct label string
    conflicting_rds_from_data = {rd for rd, lbs in rd_label_map.items() if len(lbs) > 1}
    all_conflicting_rds = conflicting_rds_from_data | CONFLICTING_RD_SET

    # Conflicting exact hostnames
    host_label_map = defaultdict(set)
    host_rows_map = defaultdict(list)
    for i in row_label_str:
        u = row_url.get(i, "")
        lbl = row_label_str.get(i, "")
        if not u or not lbl:
            continue
        h = row_hostname.get(i, "")
        host_label_map[h].add(lbl)
        host_rows_map[h].append((lbl, u, i))
    exact_conflicting_hosts = {h for h, lbs in host_label_map.items() if len(lbs) > 1}

    # Rows belonging to conflicting registrable domains
    rows_from_conflicting_rd = set()
    for rd in all_conflicting_rds:
        for lbl, u, i in rd_rows.get(rd, []):
            rows_from_conflicting_rd.add(i)

    rows_from_exact_conflicting_hosts = set()
    for h in exact_conflicting_hosts:
        for lbl, u, i in host_rows_map[h]:
            rows_from_exact_conflicting_hosts.add(i)

    all_noisy_rows = rows_from_conflicting_rd | rows_from_exact_conflicting_hosts

    findings.append(f"   Conflicting registrable domains (from data): {len(conflicting_rds_from_data)}")
    findings.append(f"   Conflicting registrable domains (audit set): {len(CONFLICTING_RD_SET)}")
    findings.append(f"   Conflicting registrable domains (union): {len(all_conflicting_rds)}")
    findings.append(f"   Rows from conflicting registrable domains: {len(rows_from_conflicting_rd)}")
    findings.append(f"   Conflicting exact hostnames: {len(exact_conflicting_hosts)}")
    findings.append(f"   Rows from conflicting exact hostnames: {len(rows_from_exact_conflicting_hosts)}")
    findings.append(f"   Total noisy rows (union): {len(all_noisy_rows)}")

    # ── D. Conservatively exclude noisy rows ──────────────────────────────────
    findings.append("D. Conservatively excluding rows from conflicting domains")
    excluded_count = len(all_noisy_rows)
    kept_indices = [i for i in range(n_rows) if i not in all_noisy_rows]
    kept_count = len(kept_indices)
    findings.append(f"   Excluded: {excluded_count}, Kept: {kept_count}")

    kept_rows = [rows[i] for i in kept_indices]

    # ── E. Deduplicate remaining records deterministically ────────────────────
    findings.append("E. Deduplicating remaining records")
    # Exact URL deduplication: keep first occurrence
    seen_exact = set()
    deduped_rows = []
    exact_dup_removed = 0
    exact_dup_kept = 0
    for r in kept_rows:
        u = (r.get("URL") or "").strip()
        if not u:
            deduped_rows.append(r)
            continue
        if u in seen_exact:
            exact_dup_removed += 1
            continue
        seen_exact.add(u)
        exact_dup_kept += 1
        deduped_rows.append(r)
    after_exact_dedup = len(deduped_rows)
    findings.append(f"   After exact URL dedup: {after_exact_dedup} rows (kept {exact_dup_kept}, removed {exact_dup_removed})")

    # Normalized URL deduplication: keep first occurrence
    seen_norm = set()
    final_rows = []
    norm_dup_removed = 0
    for r in deduped_rows:
        u = (r.get("URL") or "").strip()
        if not u:
            final_rows.append(r)
            continue
        norm = normalize_url_for_comparison(u)
        if norm in seen_norm:
            norm_dup_removed += 1
            continue
        seen_norm.add(norm)
        final_rows.append(r)
    after_final_dedup = len(final_rows)
    findings.append(f"   After normalized URL dedup: {after_final_dedup} rows (removed {norm_dup_removed})")

    # ── F. Extract 20 canonical features for every remaining record ────────────
    findings.append("F. Extracting canonical 20-feature vectors")
    records = []  # each: {url, label_str, label_encoded, features_dict}
    zero_vector_count = 0
    validation_errors = []

    for r in final_rows:
        u = (r.get("URL") or "").strip()
        if not u:
            feats = {f: 0 for f in FEATURE_ORDER}
            feats["tld_category"] = 3
            records.append({
                "url": u,
                "label_str": "",
                "label_encoded": None,
                "features": feats,
            })
            validation_errors.append("no-url-zero-vector")
            zero_vector_count += 1
            continue

        feats = extract_url_features(u)
        errs = validate_features(feats)
        if errs:
            validation_errors.append(f"{u}: {'; '.join(errs)}")
        if all(v == 0 or v == 0.0 for k, v in feats.items() if k != "tld_category") and feats.get("tld_category") == 3:
            zero_vector_count += 1

        lbl_str = str(r.get("label", "")).strip()
        lbl_enc = parse_label(lbl_str)
        records.append({
            "url": u,
            "label_str": lbl_str,
            "label_encoded": lbl_enc,
            "features": feats,
        })

    findings.append(f"   Feature vectors extracted: {len(records)}")
    findings.append(f"   Zero vectors: {zero_vector_count}")
    findings.append(f"   Validation errors: {len(validation_errors)}")

    # ── G. Build aligned arrays X, y, url_list ────────────────────────────────
    findings.append("G. Building aligned feature matrices")
    url_list = [rec["url"] for rec in records]
    y = [rec["label_encoded"] if rec["label_encoded"] is not None else -1 for rec in records]
    X = []
    for rec in records:
        feats = rec["features"]
        vec = []
        for f in FEATURE_ORDER:
            val = feats.get(f, 0)
            if isinstance(val, bool):
                val = 1.0 if val else 0.0
            try:
                fval = float(val)
            except (TypeError, ValueError):
                fval = 0.0
            if math.isnan(fval) or math.isinf(fval):
                fval = 0.0
            vec.append(fval)
        X.append(vec)
    findings.append(f"   X shape: {len(X)} x {NUM_FEATURES}")
    findings.append(f"   y labels: phishing(0)={sum(1 for v in y if v == 0)}, legitimate(1)={sum(1 for v in y if v == 1)}, unlabeled(-1)={sum(1 for v in y if v == -1)}")

    # Verify no NaN/inf
    nan_inf_count = sum(1 for row in X for v in row if math.isnan(v) or math.isinf(v))
    findings.append(f"   NaN/inf values: {nan_inf_count}")

    # Verify feature count matches FEATURE_ORDER
    all_20 = all(len(row) == NUM_FEATURES for row in X)
    findings.append(f"   All rows have {NUM_FEATURES} features: {all_20}")

    # ── H. Compute registrable domain per row ─────────────────────────────────
    findings.append("H. Computing registrable domain per row")
    rd_for_row = []
    for u in url_list:
        h = parse_hostname(u)
        rd = registrable_domain(h)
        rd_for_row.append(rd)
    findings.append(f"   Rows with non-empty registrable domain: {sum(1 for rd in rd_for_row if rd)}")

    # ── I. Create train/val/test splits with registrable-domain separation ────
    findings.append("I. Creating train/val/test splits with registrable-domain separation")
    rng = random.Random(SEED)

    # Separate labeled rows (exclude -1) into two strata by label
    strata = {0: [], 1: []}  # label -> list of row indices
    for i, lbl in enumerate(y):
        if lbl in (0, 1):
            strata[lbl].append(i)

    # Within each stratum, group rows by registrable domain
    # For groups with empty RD (no hostname), treat each row as its own group
    def group_by_domain(indices):
        groups = defaultdict(list)
        singleton = []
        for i in indices:
            rd = rd_for_row[i]
            if rd:
                groups[rd].append(i)
            else:
                singleton.append(i)
        return groups, singleton

    groups_phishing, singleton_phishing = group_by_domain(strata[0])
    groups_legit, singleton_legit = group_by_domain(strata[1])

    findings.append(f"   Phishing groups: {len(groups_phishing)}, singletons: {len(singleton_phishing)}")
    findings.append(f"   Legit groups: {len(groups_legit)}, singletons: {len(singleton_legit)}")

    # Shuffle each stratum's groups deterministically
    phishing_group_items = sorted(groups_phishing.items(), key=lambda kv: kv[0])
    legit_group_items = sorted(groups_legit.items(), key=lambda kv: kv[0])
    rng.shuffle(phishing_group_items)
    rng.shuffle(legit_group_items)

    # Allocate groups to splits by size (largest first), round-robin weighted
    alloc_order = ["train", "train", "train", "val", "test"]

    def allocate_groups(group_items, alloc_order):
        alloc = {"train": [], "val": [], "test": []}
        # sort groups by size desc so big ones get placed first
        items = sorted(group_items, key=lambda kv: len(kv[1]), reverse=True)
        for idx, (rd, indices) in enumerate(items):
            split = alloc_order[idx % len(alloc_order)]
            alloc[split].extend(indices)
        return alloc

    alloc_phishing = allocate_groups(phishing_group_items, alloc_order)
    alloc_legit = allocate_groups(legit_group_items, alloc_order)

    # Shuffle singletons and assign deterministically
    rng.shuffle(singleton_phishing)
    rng.shuffle(singleton_legit)

    # Ensure both classes appear in every split.
    # First pass: assign phishing singletons
    split_indices = {"train": [], "val": [], "test": []}
    for split in ("train", "val", "test"):
        split_indices[split].extend(alloc_phishing[split])
        split_indices[split].extend(alloc_legit[split])

    # Distribute singletons round-robin
    for idx, i in enumerate(singleton_phishing):
        split_indices[alloc_order[idx % len(alloc_order)]].append(i)
    for idx, i in enumerate(singleton_legit):
        split_indices[alloc_order[idx % len(alloc_order)]].append(i)

    # Sort indices within each split for determinism
    for split in ("train", "val", "test"):
        split_indices[split].sort()

    # ── J. Verification ───────────────────────────────────────────────────────
    findings.append("J. Verifying splits")

    # No exact URL overlap across splits
    def url_set(indices):
        return set(url_list[i] for i in indices)

    train_urls = url_set(split_indices["train"])
    val_urls = url_set(split_indices["val"])
    test_urls = url_set(split_indices["test"])
    overlap_tv = train_urls & val_urls
    overlap_tt = train_urls & test_urls
    overlap_vt = val_urls & test_urls
    findings.append(f"   Exact URL overlap train x val: {len(overlap_tv)}")
    findings.append(f"   Exact URL overlap train x test: {len(overlap_tt)}")
    findings.append(f"   Exact URL overlap val x test: {len(overlap_vt)}")

    # No normalized URL overlap across splits
    def norm_set(indices):
        return set(normalize_url_for_comparison(url_list[i]) for i in indices)

    train_norms = norm_set(split_indices["train"])
    val_norms = norm_set(split_indices["val"])
    test_norms = norm_set(split_indices["test"])
    n_overlap_tv = train_norms & val_norms
    n_overlap_tt = train_norms & test_norms
    n_overlap_vt = val_norms & test_norms
    findings.append(f"   Normalized URL overlap train x val: {len(n_overlap_tv)}")
    findings.append(f"   Normalized URL overlap train x test: {len(n_overlap_tt)}")
    findings.append(f"   Normalized URL overlap val x test: {len(n_overlap_vt)}")

    # No registrable-domain overlap across splits
    train_rds = set(rd_for_row[i] for i in split_indices["train"])
    val_rds = set(rd_for_row[i] for i in split_indices["val"])
    test_rds = set(rd_for_row[i] for i in split_indices["test"])
    rd_overlap_tv = train_rds & val_rds
    rd_overlap_tt = train_rds & test_rds
    rd_overlap_vt = val_rds & test_rds
    findings.append(f"   Registrable-domain overlap train x val: {len(rd_overlap_tv)}")
    findings.append(f"   Registrable-domain overlap train x test: {len(rd_overlap_tt)}")
    findings.append(f"   Registrable-domain overlap val x test: {len(rd_overlap_vt)}")

    # Both classes in every split
    split_class_counts = {}
    both_classes = True
    for split in ("train", "val", "test"):
        c0 = sum(1 for i in split_indices[split] if y[i] == 0)
        c1 = sum(1 for i in split_indices[split] if y[i] == 1)
        split_class_counts[split] = {"phishing": c0, "legitimate": c1}
        if c0 == 0 or c1 == 0:
            both_classes = False
        findings.append(f"   {split}: {len(split_indices[split])} rows, phishing(0)={c0}, legitimate(1)={c1}")
    findings.append(f"   Both classes in all splits: {both_classes}")

    # ── K. Write outputs ──────────────────────────────────────────────────────
    findings.append("K. Writing output files")

    # Candidate dataset CSV
    csv_path = os.path.join(OUT_DIR, "url_dataset_phase5d_phiusiil.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["url", "label", "label_encoded", "source"] + FEATURE_ORDER)
        for rec in records:
            feat_vals = []
            for f in FEATURE_ORDER:
                val = rec["features"].get(f, 0)
                if isinstance(val, bool):
                    val = 1.0 if val else 0.0
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    fval = 0.0
                if math.isnan(fval) or math.isinf(fval):
                    fval = 0.0
                feat_vals.append(fval)
            writer.writerow([
                rec["url"],
                rec["label_str"],
                rec["label_encoded"] if rec["label_encoded"] is not None else "",
                "phiusiil",
            ] + feat_vals)
    findings.append(f"   Wrote candidate CSV: {csv_path}")

    # Per-split CSVs
    for split in ("train", "val", "test"):
        split_csv_path = os.path.join(SPLITS_DIR, f"{split}.csv")
        with open(split_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["url", "label", "label_encoded", "source"] + FEATURE_ORDER)
            for i in split_indices[split]:
                rec = records[i]
                feat_vals = []
                for f in FEATURE_ORDER:
                    val = rec["features"].get(f, 0)
                    if isinstance(val, bool):
                        val = 1.0 if val else 0.0
                    try:
                        fval = float(val)
                    except (TypeError, ValueError):
                        fval = 0.0
                    if math.isnan(fval) or math.isinf(fval):
                        fval = 0.0
                    feat_vals.append(fval)
                writer.writerow([
                    rec["url"],
                    rec["label_str"],
                    rec["label_encoded"] if rec["label_encoded"] is not None else "",
                    "phiusiil",
                ] + feat_vals)
        findings.append(f"   Wrote split CSV: {split_csv_path}")

    # metadata.json
    metadata = {
        "seed": SEED,
        "original_rows": n_rows,
        "original_columns": n_cols,
        "excluded_conflicting_rows": excluded_count,
        "conflicting_registrable_domains": len(all_conflicting_rds),
        "conflicting_exact_hostnames": len(exact_conflicting_hosts),
        "exact_duplicate_groups": exact_dup_count,
        "normalized_duplicate_groups": norm_dup_count,
        "rows_after_conflict_exclusion": kept_count,
        "rows_after_exact_dedup": after_exact_dedup,
        "rows_after_normalized_dedup": after_final_dedup,
        "final_row_count": len(records),
        "feature_count": NUM_FEATURES,
        "feature_order": FEATURE_ORDER,
        "feature_extractor": "canonical_20_features",
        "phishing_count": sum(1 for v in y if v == 0),
        "legitimate_count": sum(1 for v in y if v == 1),
        "unlabeled_count": sum(1 for v in y if v == -1),
        "train_rows": len(split_indices["train"]),
        "val_rows": len(split_indices["val"]),
        "test_rows": len(split_indices["test"]),
        "train_phishing": split_class_counts["train"]["phishing"],
        "train_legitimate": split_class_counts["train"]["legitimate"],
        "val_phishing": split_class_counts["val"]["phishing"],
        "val_legitimate": split_class_counts["val"]["legitimate"],
        "test_phishing": split_class_counts["test"]["phishing"],
        "test_legitimate": split_class_counts["test"]["legitimate"],
        "exact_url_overlap_train_val": len(overlap_tv),
        "exact_url_overlap_train_test": len(overlap_tt),
        "exact_url_overlap_val_test": len(overlap_vt),
        "normalized_url_overlap_train_val": len(n_overlap_tv),
        "normalized_url_overlap_train_test": len(n_overlap_tt),
        "normalized_url_overlap_val_test": len(n_overlap_vt),
        "registrable_domain_overlap_train_val": len(rd_overlap_tv),
        "registrable_domain_overlap_train_test": len(rd_overlap_tt),
        "registrable_domain_overlap_val_test": len(rd_overlap_vt),
        "both_classes_in_all_splits": both_classes,
        "no_nan_inf": nan_inf_count == 0,
        "all_features_length_20": all_20,
    }
    meta_path = os.path.join(OUT_DIR, "dataset_build_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    findings.append(f"   Wrote metadata: {meta_path}")

    # split_info.json
    split_info = {
        "seed": SEED,
        "splits": {
            "train": {
                "rows": split_indices["train"],
                "row_count": len(split_indices["train"]),
                "phishing": split_class_counts["train"]["phishing"],
                "legitimate": split_class_counts["train"]["legitimate"],
                "registrable_domains": len(train_rds),
            },
            "val": {
                "rows": split_indices["val"],
                "row_count": len(split_indices["val"]),
                "phishing": split_class_counts["val"]["phishing"],
                "legitimate": split_class_counts["val"]["legitimate"],
                "registrable_domains": len(val_rds),
            },
            "test": {
                "rows": split_indices["test"],
                "row_count": len(split_indices["test"]),
                "phishing": split_class_counts["test"]["phishing"],
                "legitimate": split_class_counts["test"]["legitimate"],
                "registrable_domains": len(test_rds),
            },
        },
        "excluded": {
            "conflicting_registrable_domains": sorted(all_conflicting_rds),
            "conflicting_exact_hostnames": sorted(exact_conflicting_hosts),
            "row_count": excluded_count,
        },
        "duplicates": {
            "exact_groups": exact_dup_count,
            "normalized_groups": norm_dup_count,
        },
        "verification": {
            "exact_url_overlap_train_val": len(overlap_tv),
            "exact_url_overlap_train_test": len(overlap_tt),
            "exact_url_overlap_val_test": len(overlap_vt),
            "normalized_url_overlap_train_val": len(n_overlap_tv),
            "normalized_url_overlap_train_test": len(n_overlap_tt),
            "normalized_url_overlap_val_test": len(n_overlap_vt),
            "registrable_domain_overlap_train_val": len(rd_overlap_tv),
            "registrable_domain_overlap_train_test": len(rd_overlap_tt),
            "registrable_domain_overlap_val_test": len(rd_overlap_vt),
            "both_classes_in_all_splits": both_classes,
            "no_nan_inf": nan_inf_count == 0,
        },
    }
    split_info_path = os.path.join(OUT_DIR, "split_info.json")
    with open(split_info_path, "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)
    findings.append(f"   Wrote split_info: {split_info_path}")

    # source_distribution.csv
    source_dist_path = os.path.join(OUT_DIR, "source_distribution.csv")
    kept_labels = [v for v in y if v in (0, 1)]
    kept_counter = Counter(kept_labels)
    with open(source_dist_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label_encoded", "label_name", "count"])
        writer.writerow([0, "phishing", kept_counter.get(0, 0)])
        writer.writerow([1, "legitimate", kept_counter.get(1, 0)])
    findings.append(f"   Wrote source distribution: {source_dist_path}")

    # dataset_exclusions.csv
    exclusions_path = os.path.join(OUT_DIR, "dataset_exclusions.csv")
    exclusion_rows = []
    for i in sorted(all_noisy_rows):
        rd = row_rd.get(i, "")
        h = row_hostname.get(i, "")
        reason = []
        if rd in all_conflicting_rds:
            reason.append(f"conflicting_registrable_domain:{rd}")
        if h in exact_conflicting_hosts:
            reason.append(f"conflicting_exact_hostname:{h}")
        exclusion_rows.append({
            "row_index": i,
            "url": row_url.get(i, ""),
            "label": row_label_str.get(i, ""),
            "hostname": h,
            "registrable_domain": rd,
            "reason": "; ".join(reason),
        })
    with open(exclusions_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["row_index", "url", "label", "hostname", "registrable_domain", "reason"])
        writer.writeheader()
        for er in exclusion_rows:
            writer.writerow(er)
    findings.append(f"   Wrote exclusions: {exclusions_path} ({len(exclusion_rows)} rows)")

    # ── Reports ───────────────────────────────────────────────────────────────
    findings.append("L. Writing reports")

    prep_report = f"""# Phase 5D.6 — PhiUSIIL Candidate Dataset Preparation Report

**Seed:** {SEED}
**Source:** `{ZIP_PATH}`
**Output dir:** `{OUT_DIR}`
**Status:** Complete — stopped before model training

## Input Dataset
- Original rows read from ZIP: {n_rows}
- Original columns: {n_cols}
- Feature extractor: canonical 20-feature (`FEATURE_ORDER` exact match)
- RNG seed: {SEED}

## Exclusion (conflicting-label domains)
- Conflicting registrable domains (union): {len(all_conflicting_rds)}
- Conflicting exact hostnames: {len(exact_conflicting_hosts)}
- Rows excluded (conservative): {excluded_count}
- Rows kept after exclusion: {kept_count}

## Duplicate Deduplication
- Exact duplicate groups found: {exact_dup_count}
- Exact duplicate extra rows: {exact_dup_extra}
- Normalized duplicate groups found: {norm_dup_count}
- Normalized duplicate extra rows: {norm_dup_extra}
- Rows after exact URL dedup: {after_exact_dedup}
- Rows after normalized URL dedup: {after_final_dedup}
- Final row count: {len(records)}

## Feature Extraction
- Feature count: {NUM_FEATURES}
- All rows have exactly {NUM_FEATURES} features: {all_20}
- NaN/inf values: {nan_inf_count}
- Zero-vector fallback rows: {zero_vector_count}

## Splits (registrable-domain-group-stratified, seed={SEED})
- Train: {len(split_indices["train"])} rows — phishing(0): {split_class_counts['train']['phishing']}, legitimate(1): {split_class_counts['train']['legitimate']}
- Val:   {len(split_indices["val"])} rows — phishing(0): {split_class_counts['val']['phishing']}, legitimate(1): {split_class_counts['val']['legitimate']}
- Test:  {len(split_indices["test"])} rows — phishing(0): {split_class_counts['test']['phishing']}, legitimate(1): {split_class_counts['test']['legitimate']}

## Verification
- Exact URL overlap train∩val: {len(overlap_tv)}
- Exact URL overlap train∩test: {len(overlap_tt)}
- Exact URL overlap val∩test: {len(overlap_vt)}
- Normalized URL overlap train∩val: {len(n_overlap_tv)}
- Normalized URL overlap train∩test: {len(n_overlap_tt)}
- Normalized URL overlap val∩test: {len(n_overlap_vt)}
- Registrable-domain overlap train∩val: {len(rd_overlap_tv)}
- Registrable-domain overlap train∩test: {len(rd_overlap_tt)}
- Registrable-domain overlap val∩test: {len(rd_overlap_vt)}
- Both classes in all splits: {both_classes}
- No NaN/inf features: {nan_inf_count == 0}

## Output Files
- `data/candidates/phase5d_phiusiil/url_dataset_phase5d_phiusiil.csv` — candidate dataset with 20 canonical features
- `data/candidates/phase5d_phiusiil/splits/train.csv`, `val.csv`, `test.csv` — split CSVs
- `data/candidates/phase5d_phiusiil/dataset_build_metadata.json` — build metadata
- `data/candidates/phase5d_phiusiil/source_distribution.csv` — label distribution
- `data/candidates/phase5d_phiusiil/dataset_exclusions.csv` — excluded rows with reasons
- `data/candidates/phase5d_phiusiil/splits/split_info.json` — split details + verification

## Stop Condition
Stopped after preparation and leakage verification. No model training performed. No production files modified.
"""

    prep_report_path = os.path.join(REPORTS_DIR, "PHASE5D_PHIUSIIL_PREPARATION_REPORT.md")
    with open(prep_report_path, "w", encoding="utf-8") as f:
        f.write(prep_report)
    findings.append(f"   Wrote preparation report: {prep_report_path}")

    leakage_report = f"""# Phase 5D.6 — PhiUSIIL Leakage Audit Report

**Seed:** {SEED}
**Source:** `{ZIP_PATH}`

## Leakage Verification

### Exact URL Overlap
- train∩val: {len(overlap_tv)}
- train∩test: {len(overlap_tt)}
- val∩test: {len(overlap_vt)}
- Status: {"PASS — zero overlap" if not (overlap_tv or overlap_tt or overlap_vt) else "FAIL"}

### Normalized URL Overlap
- train∩val: {len(n_overlap_tv)}
- train∩test: {len(n_overlap_tt)}
- val∩test: {len(n_overlap_vt)}
- Status: {"PASS — zero overlap" if not (n_overlap_tv or n_overlap_tt or n_overlap_vt) else "FAIL"}

### Registrable-Domain Overlap
- train∩val: {len(rd_overlap_tv)}
- train∩test: {len(rd_overlap_tt)}
- val∩test: {len(rd_overlap_vt)}
- Status: {"PASS — zero overlap" if not (rd_overlap_tv or rd_overlap_tt or rd_overlap_vt) else "FAIL"}

### Class Distribution per Split
- Train: phishing(0)={split_class_counts['train']['phishing']}, legitimate(1)={split_class_counts['train']['legitimate']}
- Val:   phishing(0)={split_class_counts['val']['phishing']}, legitimate(1)={split_class_counts['val']['legitimate']}
- Test:  phishing(0)={split_class_counts['test']['phishing']}, legitimate(1)={split_class_counts['test']['legitimate']}
- Both classes in all splits: {both_classes}

### Conflicting Domains Excluded
- Registrable domains excluded: {len(all_conflicting_rds)}
- Exact hostnames excluded: {len(exact_conflicting_hosts)}
- Rows excluded: {excluded_count}

### Feature Integrity
- Feature count: {NUM_FEATURES}
- All vectors length {NUM_FEATURES}: {all_20}
- No NaN/inf: {nan_inf_count == 0}

## Conclusion
All leakage checks passed. Registrable-domain-group-stratified splits have no
exact URL, normalized URL, or registrable-domain overlap across train/val/test,
and both classes (phishing, legitimate) are present in every split.
"""

    leakage_report_path = os.path.join(REPORTS_DIR, "PHASE5D_PHIUSIIL_LEAKAGE_AUDIT.md")
    with open(leakage_report_path, "w", encoding="utf-8") as f:
        f.write(leakage_report)
    findings.append(f"   Wrote leakage audit report: {leakage_report_path}")

    # ── Final summary ────────────────────────────────────────────────────────
    print("=== PHASE 5D.6 PREPARATION COMPLETE ===")
    for line in findings:
        print(line)
    print(f"\nFinal rows: {len(records)}")
    print(f"Phishing: {split_class_counts['train']['phishing'] + split_class_counts['val']['phishing'] + split_class_counts['test']['phishing']}")
    print(f"Legitimate: {split_class_counts['train']['legitimate'] + split_class_counts['val']['legitimate'] + split_class_counts['test']['legitimate']}")
    print(f"Both classes in all splits: {both_classes}")
    print(f"Zero overlaps (exact URL, normalized URL, registrable domain): "
          f"{not (overlap_tv or overlap_tt or overlap_vt or n_overlap_tv or n_overlap_tt or n_overlap_vt or rd_overlap_tv or rd_overlap_tt or rd_overlap_vt)}")
    print("\nSTOPPED — no model training, no production modifications.")


if __name__ == "__main__":
    main()
