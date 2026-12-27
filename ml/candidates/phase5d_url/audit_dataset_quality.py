"""
Phase 5D.5 — Dataset quality and bias audit
Cyber Shield AI

Candidate-only audit of data/candidates/phase5d_url/url_dataset_phase5d.csv.
Reads only candidate data; writes only to reports/. No production code or model
touched, no existing data modified.

Computes:
  * label / source distribution and imbalance ratio
  * feature completeness (missing / non-finite counts per feature)
  * per-class feature means (to surface class-separated / leaked features)
  * duplicate URL count
  * URL-length / hostname-length sanity ranges
  * https vs scheme presence correlation
  * Writes a JSON summary used by PHASE5D_DATASET_QUALITY_AND_BIAS_REPORT.md
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.candidates.phase5d_url.canonical_url_features import FEATURE_ORDER  # noqa: E402

DATA_CSV = Path("data/candidates/phase5d_url_recovered/url_dataset_phase5d.csv")
OUT_JSON = Path("reports/PHASE5D_DATASET_QUALITY_AND_BIAS_SUMMARY.json")


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def audit():
    rows = []
    with open(DATA_CSV, "rb") as f:
        text = f.read().decode("utf-8")
    reader = csv.DictReader(text.splitlines())
    for row in reader:
        rows.append(row)

    total = len(rows)
    labels = Counter(r["label"] for r in rows)
    sources = Counter(r["source"] for r in rows)

    # --- completeness ----------------------------------------------------
    missing = {f: 0 for f in FEATURE_ORDER}
    nonfinite = {f: 0 for f in FEATURE_ORDER}
    nonnumeric = {f: 0 for f in FEATURE_ORDER}
    for r in rows:
        for f in FEATURE_ORDER:
            v = r.get(f, "")
            if v == "" or v is None:
                missing[f] += 1
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                nonnumeric[f] += 1
                continue
            if math.isnan(fv) or math.isinf(fv):
                nonfinite[f] += 1

    # --- duplicates ------------------------------------------------------
    urls = [r["url"] for r in rows]
    dup_count = total - len(set(urls))

    # --- per-class feature means -----------------------------------------
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)

    class_means = {}
    for label, group in by_label.items():
        class_means[label] = {}
        for f in FEATURE_ORDER:
            vals = []
            for r in group:
                try:
                    vals.append(float(r[f]))
                except (TypeError, ValueError):
                    pass
            class_means[label][f] = round(mean(vals), 6)

    # --- URL length sanity -----------------------------------------------
    lengths = [len(r["url"]) for r in rows]
    host_lengths = [float(r["hostname_length"]) for r in rows]

    # --- https vs scheme presence ----------------------------------------
    https_count = sum(1 for r in rows if float(r["https_indicator"]) == 1.0)
    explicit_scheme_count = sum(1 for r in rows if float(r["has_explicit_scheme"]) == 1.0)

    # --- binary indicator spread -----------------------------------------
    indicators = ["https_indicator", "has_explicit_scheme", "ip_host_indicator",
                  "port_indicator", "has_fragment", "has_executable",
                  "is_shortened"]
    indicator_spread = {}
    for f in indicators:
        ones = sum(1 for r in rows if float(r[f]) == 1.0)
        indicator_spread[f] = {"ones": ones, "zeros": total - ones,
                               "one_ratio": round(ones / total, 6)}

    # --- tld category distribution ---------------------------------------
    tld_dist = Counter(int(float(r["tld_category"])) for r in rows)

    summary = {
        "phase": "5D.5",
        "dataset": str(DATA_CSV),
        "total_records": total,
        "label_distribution": dict(labels),
        "source_distribution": dict(sources),
        "imbalance_ratio_phishing_to_safe": round(labels.get("phishing", 0) / max(1, labels.get("safe", 1)), 4),
        "duplicate_urls": dup_count,
        "url_length": {"min": min(lengths), "max": max(lengths), "mean": round(mean(lengths), 2)},
        "hostname_length": {"min": min(host_lengths), "max": max(host_lengths), "mean": round(mean(host_lengths), 2)},
        "https_count": https_count,
        "explicit_scheme_count": explicit_scheme_count,
        "https_ratio": round(https_count / total, 6),
        "missing_features": missing,
        "nonfinite_features": nonfinite,
        "nonnumeric_features": nonnumeric,
        "class_means": class_means,
        "indicator_spread": indicator_spread,
        "tld_category_distribution": dict(tld_dist),
        "num_features": len(FEATURE_ORDER),
        "feature_order": FEATURE_ORDER,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"total={total} labels={dict(labels)} sources={dict(sources)}")
    print(f"duplicates={dup_count} https={https_count} explicit_scheme={explicit_scheme_count}")
    print(f"url_length min={min(lengths)} max={max(lengths)} mean={mean(lengths):.1f}")
    print(f"missing_features total={sum(missing.values())} nonfinite={sum(nonfinite.values())} nonnumeric={sum(nonnumeric.values())}")
    print(f"wrote {OUT_JSON}")
    return summary


if __name__ == "__main__":
    audit()
