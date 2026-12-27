"""
Read-only PhiUSIIL dataset audit (candidate-only, no training).
Reads CSV directly from ZIP into memory; never extracts to disk.
Static parsing only; no network; no URL execution; python -I.
"""
import csv
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from urllib.parse import urlparse

sys.path.insert(0, r"C:\Users\Adithya N\my-app\ml\candidates\phase5d_url")
from canonical_url_features import (
    FEATURE_ORDER, NUM_FEATURES, extract_url_features,
    features_to_vector, validate_features,
)

ZIP_PATH = r"C:\Users\Adithya N\my-app\data\external\phiusiil\PhiUSIIL_Phishing_URL_Dataset.csv.zip"

RESULTS = {
    "zip_integrity": {},
    "schema": {},
    "labels": {},
    "duplicates_exact": {},
    "duplicates_normalized": {},
    "conflicting_domains": {},
    "registrable_domain_overlap": {},
    "parser_compatibility": {},
    "mismatch_risks": {},
}


def add(section, key, value):
    RESULTS[section][key] = value


def registrable_domain(hostname):
    if not hostname or "." not in hostname:
        return hostname
    labels = hostname.split(".")
    if len(labels) >= 2:
        return ".".join(labels[-2:])
    return hostname


def normalize_url(url):
    u = (url or "").strip().lower()
    if u.endswith("/"):
        u = u[:-1]
    u = re.sub(r":80$", "", u)
    u = re.sub(r":443$", "", u)
    if "://" in u:
        u = u.split("://", 1)[1]
    return u


def hostname_of(u):
    try:
        p = urlparse(u if "://" in u else "http://" + u)
        return p.hostname or ""
    except Exception:
        return ""


def main():
    findings_log = []

    # ---------- 1. ZIP integrity + read CSV from member ----------
    with zipfile.ZipFile(ZIP_PATH) as zf:
        names = zf.namelist()
        add("zip_integrity", "members", names)
        add("zip_integrity", "member_count", len(names))
        bad = zf.testzip()
        add("zip_integrity", "testzip_bad_member", bad)  # None = all OK
        add("zip_integrity", "crc_ok", bad is None)
        csv_name = None
        for n in names:
            if n.lower().endswith(".csv"):
                csv_name = n
                break
        add("zip_integrity", "csv_member", csv_name)
        if csv_name is None:
            print("No CSV member found in ZIP.")
            print(json.dumps(RESULTS, indent=2))
            return

        with zf.open(csv_name) as fh:
            text = io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline="")
            reader = csv.DictReader(text)
            fieldnames = reader.fieldnames
            rows = list(reader)

    # ---------- 2. Schema ----------
    n_cols = len(fieldnames) if fieldnames else 0
    add("schema", "num_columns", n_cols)
    add("schema", "column_names", fieldnames)
    add("schema", "num_rows", len(rows))
    has_url_col = fieldnames and "URL" in fieldnames
    has_label_col = fieldnames and "label" in fieldnames
    add("schema", "has_URL_column", has_url_col)
    add("schema", "has_label_column", has_label_col)
    findings_log.append(f"columns={n_cols}, url_col={has_url_col}, label_col={has_label_col}, rows={len(rows)}")

    # ---------- 3. Labels ----------
    label_counter = Counter()
    missing_label = 0
    non_string_url = 0
    empty_url = 0
    for r in rows:
        lbl = r.get("label")
        if lbl is None or str(lbl).strip() == "":
            missing_label += 1
            continue
        label_counter[str(lbl).strip()] += 1
        u = r.get("URL")
        if not isinstance(u, str):
            non_string_url += 1
        elif u.strip() == "":
            empty_url += 1

    add("labels", "label_value_counts", dict(label_counter))
    add("labels", "missing_label_count", missing_label)
    add("labels", "non_string_url_count", non_string_url)
    add("labels", "empty_url_count", empty_url)

    legit = label_counter.get("1", 0)
    phish = label_counter.get("0", 0)
    add("labels", "legitimate_count_1", legit)
    add("labels", "phishing_count_0", phish)
    findings_log.append(f"label 1 (legitimate)={legit}, label 0 (phishing)={phish}, missing={missing_label}")

    # ---------- 4. Exact duplicates ----------
    url_counter = Counter()
    for r in rows:
        u = r.get("URL")
        if isinstance(u, str) and u.strip():
            url_counter[u.strip()] += 1
    exact_dups = {u: c for u, c in url_counter.items() if c > 1}
    add("duplicates_exact", "unique_urls", len(url_counter))
    add("duplicates_exact", "duplicate_url_groups", len(exact_dups))
    add("duplicates_exact", "extra_duplicate_rows", sum(c - 1 for c in exact_dups.values()))
    add("duplicates_exact", "sample_duplicate_urls", list(exact_dups.keys())[:10])
    findings_log.append(f"exact dup groups={len(exact_dups)}, extra rows={sum(c-1 for c in exact_dups.values())}")

    # ---------- 5. Normalized duplicates ----------
    norm_counter = Counter()
    for r in rows:
        u = r.get("URL")
        if isinstance(u, str) and u.strip():
            norm_counter[normalize_url(u)] += 1
    norm_dups = {n: c for n, c in norm_counter.items() if c > 1}
    add("duplicates_normalized", "unique_normalized", len(norm_counter))
    add("duplicates_normalized", "duplicate_normalized_groups", len(norm_dups))
    add("duplicates_normalized", "extra_normalized_rows", sum(c - 1 for c in norm_dups.values()))
    findings_log.append(f"normalized dup groups={len(norm_dups)}, extra rows={sum(c-1 for c in norm_dups.values())}")

    # ---------- 6. Conflicting domains ----------
    host_label_map = defaultdict(set)
    regd_label_map = defaultdict(set)
    host_rows = defaultdict(list)
    for r in rows:
        u = (r.get("URL") or "").strip()
        lbl = (r.get("label") or "").strip()
        if not u or not lbl:
            continue
        h = hostname_of(u)
        if not h:
            continue
        host_label_map[h].add(lbl)
        host_rows[h].append((lbl, u))
        regd_label_map[registrable_domain(h)].add(lbl)

    exact_conflicts = {h: sorted(lbs) for h, lbs in host_label_map.items() if len(lbs) > 1}
    regd_conflicts = {rd: sorted(lbs) for rd, lbs in regd_label_map.items() if len(lbs) > 1}
    add("conflicting_domains", "exact_hostname_conflict_count", len(exact_conflicts))
    add("conflicting_domains", "exact_hostname_conflicts", dict(list(exact_conflicts.items())[:60]))
    add("conflicting_domains", "registrable_domain_conflict_count", len(regd_conflicts))
    add("conflicting_domains", "registrable_domain_conflicts", dict(list(regd_conflicts.items())[:60]))
    findings_log.append(f"exact hostname conflicts={len(exact_conflicts)}, registrable conflicts={len(regd_conflicts)}")

    conflict_detail = {}
    for h, lbs in sorted(exact_conflicts.items()):
        rows_lbl = Counter(l for l, _ in host_rows[h])
        conflict_detail[h] = {
            "labels": sorted(lbs),
            "rows_per_label": dict(rows_lbl),
            "sample_urls": [u for _, u in host_rows[h]][:5],
        }
    add("registrable_domain_overlap", "exact_conflict_detail", conflict_detail)

    # ---------- 7. Parser compatibility ----------
    parse_failures = 0
    scheme_missing_count = 0
    rows_tested = 0
    samples_ok = []
    samples_bad = []
    for i, r in enumerate(rows):
        u = (r.get("URL") or "").strip()
        if not u:
            continue
        rows_tested += 1
        if "://" not in u:
            scheme_missing_count += 1
        try:
            feats = extract_url_features(u)
            errs = validate_features(feats)
            vec = features_to_vector(feats)
            if errs or len(vec) != NUM_FEATURES:
                parse_failures += 1
                if len(samples_bad) < 10:
                    samples_bad.append({"row": i, "url": u[:120], "errors": errs})
            if len(samples_ok) < 5:
                samples_ok.append({
                    "row": i, "url": u[:100],
                    "tld_category": feats["tld_category"],
                    "hostname_length": feats.get("hostname_length"),
                    "path_depth": feats.get("path_depth"),
                    "has_explicit_scheme": feats.get("has_explicit_scheme"),
                })
        except Exception as e:
            parse_failures += 1
            if len(samples_bad) < 10:
                samples_bad.append({"row": i, "url": u[:120], "exception": str(e)})

    add("parser_compatibility", "rows_tested", rows_tested)
    add("parser_compatibility", "scheme_missing_count", scheme_missing_count)
    add("parser_compatibility", "parse_failures", parse_failures)
    add("parser_compatibility", "feature_count", NUM_FEATURES)
    add("parser_compatibility", "feature_order", FEATURE_ORDER)
    add("parser_compatibility", "ok_samples", samples_ok)
    add("parser_compatibility", "bad_samples", samples_bad)
    findings_log.append(f"rows_tested={rows_tested}, failures={parse_failures}, scheme_missing={scheme_missing_count}")

    # ---------- 8. Mismatch / risk identification ----------
    risks = []
    if not has_url_col:
        risks.append("Missing 'URL' column — cannot extract canonical features.")
    if not has_label_col:
        risks.append("Missing 'label' column — no target for candidate model.")
    if n_cols != 56:
        risks.append(f"Expected 56 columns, found {n_cols} — precomputed feature columns may be present or missing.")
    if legit != 134850 or phish != 100945:
        risks.append(f"Published stats (legit 134,850 / phishing 100,945) do not match actual (legit {legit} / phishing {phish}) — do not assume published figures.")
    if missing_label > 0:
        risks.append(f"{missing_label} rows have missing labels.")
    if empty_url > 0 or non_string_url > 0:
        risks.append(f"{empty_url} empty URLs, {non_string_url} non-string URLs — extractor returns zero-vector for these.")
    if len(exact_conflicts) > 0:
        risks.append(f"{len(exact_conflicts)} hostnames carry conflicting labels — source-label noise; affects train/inference parity if not resolved.")
    if len(regd_conflicts) > 0:
        risks.append(f"{len(regd_conflicts)} registrable domains carry conflicting labels — domain-group split leakage risk.")
    if scheme_missing_count > 0:
        risks.append(f"{scheme_missing_count} URLs lack an explicit scheme — extractor prepends http:// for parsing only; url_length preserved on original.")
    if parse_failures > 0:
        risks.append(f"{parse_failures} URLs failed canonical feature validation — train/inference skew risk.")
    add("mismatch_risks", "risks", risks)
    add("mismatch_risks", "risk_count", len(risks))

    print(json.dumps(RESULTS, indent=2))
    print("\n--- FINDINGS LOG ---")
    for f in findings_log:
        print(f)


if __name__ == "__main__":
    main()
