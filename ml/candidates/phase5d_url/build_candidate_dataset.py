"""
Phase 5D.4 — Candidate dataset reconstruction script
Cyber Shield AI

Builds a parallel candidate dataset for Phase 5D candidate-only work:
  data/candidates/phase5d_url/url_dataset_phase5d.csv
  data/candidates/phase5d_url/dataset_build_metadata.json
  data/candidates/phase5d_url/dataset_exclusions.csv
  data/candidates/phase5d_url/source_distribution.csv

Candidate-only: reads only from data/processed/url/url_dataset_full.csv and
writes only under data/candidates/phase5d_url/. No production code or model is
touched, and no existing data file is modified.

The canonical feature extractor (ml/candidates/phase5d_url/canonical_url_features.py)
is applied to every URL. Rows that fail basic sanity checks are moved to
dataset_exclusions.csv with a reason; the rest form url_dataset_phase5d.csv with
all 20 canonical features appended as columns.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Ensure repo root importable
_REPO_ROOT = Path(__file__).resolve().parents[3]  # .../my-app
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.candidates.phase5d_url.canonical_url_features import (  # noqa: E402
    FEATURE_ORDER,
    extract_url_features,
    features_to_vector,
    validate_features,
)

SOURCE_CSV = Path("data/processed/url/url_dataset_full.csv")
OUT_DIR = Path("data/candidates/phase5d_url_recovered")

OUT_DATASET = OUT_DIR / "url_dataset_phase5d.csv"
OUT_METADATA = OUT_DIR / "dataset_build_metadata.json"
OUT_EXCLUSIONS = OUT_DIR / "dataset_exclusions.csv"
OUT_SOURCE_DIST = OUT_DIR / "source_distribution.csv"

# Minimum URL length below which a URL is considered too degenerate to keep.
MIN_URL_LENGTH = 3

# A URL is "excluded" if its extracted feature vector is the all-zero default
# AND the URL is non-empty (meaning extraction hit an error path) OR the URL
# is shorter than MIN_URL_LENGTH.
def _is_excluded(url: str, features: dict) -> tuple[bool, str]:
    if not url or len(url) < MIN_URL_LENGTH:
        return True, "url_too_short_or_empty"
    errs = validate_features(features)
    if errs:
        return True, "; ".join(errs)
    return False, ""


def build():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows_in = []
    with open(SOURCE_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows_in.append(row)

    total_raw = len(rows_in)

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
                {
                    "url": url,
                    "label": label,
                    "label_encoded": label_encoded,
                    "source": source,
                    "exclusion_reason": reason,
                }
            )
            continue

        # All features are finite and present; append to kept dataset.
        kept_rows.append(
            {
                "url": url,
                "label": label,
                "label_encoded": label_encoded,
                "source": source,
                **features,
            }
        )
        for f in FEATURE_ORDER:
            feature_sum[f] += float(features[f])
        feature_count += 1

    # ---- Write candidate dataset ---------------------------------------
    data_fieldnames = ["url", "label", "label_encoded", "source"] + FEATURE_ORDER
    with open(OUT_DATASET, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=data_fieldnames)
        writer.writeheader()
        for row in kept_rows:
            writer.writerow(row)

    # ---- Write exclusions ---------------------------------------------
    excl_fieldnames = ["url", "label", "label_encoded", "source", "exclusion_reason"]
    with open(OUT_EXCLUSIONS, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=excl_fieldnames)
        writer.writeheader()
        for row in excluded_rows:
            writer.writerow(row)

    # ---- Write source distribution ------------------------------------
    with open(OUT_SOURCE_DIST, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "records_in_source", "kept", "excluded"])
        for source in sorted(source_dist):
            kept = sum(1 for r in kept_rows if r["source"] == source)
            excluded = source_dist[source] - kept
            writer.writerow([source, source_dist[source], kept, excluded])

    # ---- Write build metadata -----------------------------------------
    feature_means = {}
    if feature_count:
        feature_means = {f: round(feature_sum[f] / feature_count, 6) for f in FEATURE_ORDER}

    metadata = {
        "phase": "5D.4",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_file": str(SOURCE_CSV),
        "total_raw_records": total_raw,
        "kept_records": len(kept_rows),
        "excluded_records": len(excluded_rows),
        "kept_distribution": dict(label_dist),
        "excluded_distribution": dict(
            Counter(r["label"] for r in excluded_rows)
        ),
        "feature_order": FEATURE_ORDER,
        "num_features": len(FEATURE_ORDER),
        "feature_means": feature_means,
        "min_url_length": MIN_URL_LENGTH,
        "canonical_extractor": "ml/candidates/phase5d_url/canonical_url_features.py",
        "label_map": {"safe": 0, "spam": 1, "phishing": 2, "scam": 3},
        "notes": "Candidate-only dataset for Phase 5D. No production code or data modified.",
    }
    with open(OUT_METADATA, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"total_raw={total_raw} kept={len(kept_rows)} excluded={len(excluded_rows)}")
    print(f"label_dist={dict(label_dist)}")
    print(f"sources={dict(source_dist)}")
    print(f"wrote {OUT_DATASET}")
    print(f"wrote {OUT_EXCLUSIONS}")
    print(f"wrote {OUT_SOURCE_DIST}")
    print(f"wrote {OUT_METADATA}")


if __name__ == "__main__":
    build()
