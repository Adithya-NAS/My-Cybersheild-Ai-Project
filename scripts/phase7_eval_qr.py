#!/usr/bin/env python3
"""
Phase 7 — QR decode evaluation (candidates only).

Decodes every QR image in the Phase 6.8 prepared splits using pyzbar, compares
decoded payload against the ground-truth payload recorded in the CSV, and
reports:
  - decode success rate (image decodes to *any* payload)
  - exact-match rate (decoded payload == ground-truth payload)
  - per-class breakdown (benign / malicious / tampered)

Images are treated as inert data — never opened in a browser, never resolved.
No model is trained here (QR scanner is payload-based, not a classifier).
Production files are NOT modified. Results written to models/candidates/phase7/qr_eval.json.
"""

import csv
import json
import time
from pathlib import Path
from collections import Counter

from PIL import Image
from pyzbar.pyzbar import decode as pyzbar_decode

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / "data" / "processed" / "phase6_8_training_ready" / "qr"
OUT = BASE / "models" / "candidates" / "phase7"
SEED = 42


def decode_image(path):
    """Return (decoded_text_or_None, error_or_None). Never visits URLs."""
    try:
        img = Image.open(path).convert("L")
        results = pyzbar_decode(img)
        if not results:
            return None, "no_qr_found"
        # Take the first decoded symbol; payload may be empty string
        return results[0].data.decode("utf-8", errors="replace"), None
    except Exception as e:
        return None, f"decode_exception:{type(e).__name__}"


def normalize(s):
    if s is None:
        return ""
    return str(s).strip()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"splits": {}, "overall": {}}
    t0 = time.time()

    for split in ["train", "val", "test"]:
        csv_path = PREP / f"qr_{split}.csv"
        rows = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)

        n = len(rows)
        decoded_ok = 0
        exact_match = 0
        errors = Counter()
        per_class = {}
        payload_type_counter = Counter()
        decode_error_recorded = 0

        for r in rows:
            img_path = r["file_path"]
            gt_payload = normalize(r.get("payload", ""))
            label = r.get("label", "unknown")
            payload_type = r.get("payload_type", "unknown")
            recorded_err = r.get("decode_error", "") or ""
            if recorded_err:
                decode_error_recorded += 1
            payload_type_counter[payload_type] += 1

            if label not in per_class:
                per_class[label] = {"n": 0, "decoded_ok": 0, "exact_match": 0, "errors": Counter()}
            per_class[label]["n"] += 1

            decoded, err = decode_image(img_path)
            if err:
                errors[err] += 1
                per_class[label]["errors"][err] += 1
                continue
            decoded_ok += 1
            per_class[label]["decoded_ok"] += 1
            if normalize(decoded) == gt_payload:
                exact_match += 1
                per_class[label]["exact_match"] += 1

        # Convert Counters to plain dicts for JSON
        per_class_json = {}
        for k, v in per_class.items():
            per_class_json[k] = {
                "n": v["n"],
                "decoded_ok": v["decoded_ok"],
                "exact_match": v["exact_match"],
                "decode_rate": round(v["decoded_ok"] / v["n"], 4) if v["n"] else 0.0,
                "exact_match_rate": round(v["exact_match"] / v["n"], 4) if v["n"] else 0.0,
                "errors": dict(v["errors"]),
            }

        split_result = {
            "n": n,
            "decoded_ok": decoded_ok,
            "exact_match": exact_match,
            "decode_rate": round(decoded_ok / n, 4) if n else 0.0,
            "exact_match_rate": round(exact_match / n, 4) if n else 0.0,
            "errors": dict(errors),
            "payload_types": dict(payload_type_counter),
            "recorded_decode_errors": decode_error_recorded,
            "per_class": per_class_json,
        }
        summary["splits"][split] = split_result
        print(f"[QR {split}] n={n} decoded={decoded_ok} ({split_result['decode_rate']}) "
              f"exact={exact_match} ({split_result['exact_match_rate']}) errors={dict(errors)}")

    # Overall
    all_n = sum(s["n"] for s in summary["splits"].values())
    all_decoded = sum(s["decoded_ok"] for s in summary["splits"].values())
    all_exact = sum(s["exact_match"] for s in summary["splits"].values())
    summary["overall"] = {
        "n": all_n,
        "decoded_ok": all_decoded,
        "exact_match": all_exact,
        "decode_rate": round(all_decoded / all_n, 4) if all_n else 0.0,
        "exact_match_rate": round(all_exact / all_n, 4) if all_n else 0.0,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(f"[QR OVERALL] n={all_n} decoded={all_decoded} ({summary['overall']['decode_rate']}) "
          f"exact={all_exact} ({summary['overall']['exact_match_rate']}) "
          f"elapsed={summary['overall']['elapsed_seconds']}s")

    write_path = OUT / "qr_eval.json"
    with open(write_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[QR] Results written to {write_path}")


if __name__ == "__main__":
    main()
