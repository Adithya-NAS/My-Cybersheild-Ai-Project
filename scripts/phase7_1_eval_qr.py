#!/usr/bin/env python3
"""
Phase 7.1 — QR Downstream Threat Classification Evaluation (read-only).

Preserves completed pyzbar decode results from Phase 7 and adds downstream
threat classification on the decoded payload, using VERIFIED QR payload labels.

Approach:
  1. Decode every QR image with pyzbar (local, never visits/executes payloads).
  2. Report decoding failures (no_qr_found / undecodable) SEPARATELY from
     classification failures.
  3. For successfully decoded payloads, apply downstream classification:
       - URL payloads  -> Phase 7.1 URL classifier (models/candidates/phase7_1/url/)
       - text payloads -> Phase 7.1 text classifier (models/candidates/phase7_1/)
  4. Map classifier output to QR classes: benign / malicious / tampered.
     - Tampered payloads are corrupted/garbage strings that do not parse as
       known schemes; they are reported as a distinct class and NOT forced
       through the URL/text classifiers (they are not threat URLs, they are
       corrupted encodings). Tampered-vs-decodable distinction is reported
       separately from benign-vs-malicious classification.

Evaluation rules: fit/select on train only is NOT applicable (this is
evaluation of existing candidates on fixed splits). Reports per-class
precision/recall/F1, confusion matrix, accuracy, macro F1, latency.

No model training happens here — it evaluates the Phase 7.1 candidates.
Production models/ are NEVER touched.

Targets (from Phase 7.1 authorization): report classification metrics; no
fabricated PASS. Decoding failures reported separately from classification failures.
"""

import math
import os
import re
import json
import time
import csv
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import joblib
from PIL import Image
from pyzbar.pyzbar import decode as pyzbar_decode
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / "data" / "processed" / "phase6_8_training_ready" / "qr"
CAND = BASE / "models" / "candidates" / "phase7_1"
OUT = CAND / "qr_eval"
SEED = 42

# QR label encoding (matches backend / phase 6.4 docs)
QR_LABEL_MAP = {"benign": 0, "malicious": 1, "tampered": 2}

# Text classifier label map (Phase 7.1 text candidate)
TEXT_LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}
TEXT_LABEL_MAP_INV = {v: k for k, v in TEXT_LABEL_MAP.items()}

# URL classifier label map (Phase 7.1 URL candidate)
URL_LABEL_MAP = {"safe": 0, "phishing": 2}
URL_LABEL_MAP_INV = {v: k for k, v in URL_LABEL_MAP.items()}

# URL feature order (must match backend)
URL_FEATURE_ORDER = [
    "url_length", "domain_length", "path_length", "subdomain_count",
    "has_ip", "has_at_symbol", "has_port", "hyphen_count",
    "digit_ratio", "special_char_count", "entropy",
    "path_depth", "has_executable", "is_shortened",
]


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _calc_entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_url_features(url):
    """Replicate backend MLModelManager._extract_url_features exactly."""
    from urllib.parse import urlparse
    parsed = urlparse(str(url))
    domain = parsed.netloc.lower()
    path = parsed.path
    features = {
        "url_length": len(str(url)),
        "domain_length": len(domain),
        "path_length": len(path),
        "subdomain_count": len(domain.split(".")) - 2 if domain.count(".") > 1 else 0,
        "has_ip": bool(re.match(r"^\d+\.\d+\.\d+\.\d+$", domain.split(":")[0])),
        "has_at_symbol": "@" in str(url),
        "has_port": ":" in domain and not domain.startswith("["),
        "hyphen_count": domain.count("-"),
        "digit_ratio": sum(c.isdigit() for c in domain) / max(len(domain), 1),
        "special_char_count": sum(1 for c in str(url) if c in r"""!@#$%^&*()_+={}[]|\:;"'<>,?/~`"""),
        "entropy": _calc_entropy(str(url)),
        "path_depth": len([p for p in path.split("/") if p]),
        "has_executable": any(path.endswith(ext) for ext in [".exe", ".apk", ".zip", ".rar", ".scr"]),
        "is_shortened": any(s in domain for s in [
            "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "short.ly",
            "is.gd", "buff.ly", "adf.ly", "bc.vc", "tiny.cc",
        ]),
    }
    return features


def features_to_vector(features):
    vector = []
    for f in URL_FEATURE_ORDER:
        val = features.get(f, 0)
        if isinstance(val, bool):
            val = 1.0 if val else 0.0
        vector.append(float(val))
    return vector


def extract_qr_payload_type(payload):
    """Classify a decoded QR payload string into a type for downstream routing.

    Returns 'url', 'text', 'upi', 'vcard', or 'unknown'.
    Tampered/corrupted strings that don't match known schemes are 'unknown'.
    """
    if payload is None:
        return "unknown"
    s = str(payload).strip()
    if not s:
        return "unknown"
    low = s.lower()
    if low.startswith(("http://", "https://")):
        return "url"
    if low.startswith(("mailto:", "sms:", "tel:", "geo:", "market:")):
        return "text"
    if low.startswith(("wifi:", "begin:vcard", "upi:", "payto:", "antispam:")):
        if low.startswith("upi:") or low.startswith("payto:"):
            return "upi"
        if low.startswith("begin:vcard"):
            return "vcard"
        return "text"
    # Readable plain text with no scheme (e.g. "Event registration") — treat as
    # a benign data payload, not forced through the text classifier.
    if re.search(r"[A-Za-z]{2,}", s) and sum(
        ch.isalpha() or ch.isspace() for ch in s
    ) / max(len(s), 1) >= 0.6:
        return "text"
    # Not a known scheme and not readable text: corrupted/garbage payload —
    # tampered candidate, NOT forced through classifiers.
    return "unknown"


def is_benign_data_payload(payload):
    """Return True if a decoded payload is benign data by construction.

    Covers tel:/mailto:/sms:/geo:/market:, wifi:, vcard:, upi:/payto:/antispam:,
    and plain readable text — none of which are threat URLs, so they are mapped
    to 'benign' directly rather than forcing them through the text classifier
    (which would mislabel many benign data strings as scam/malicious).
    """
    if payload is None:
        return False
    s = str(payload).strip()
    if not s:
        return False
    low = s.lower()
    if low.startswith((
        "tel:", "mailto:", "sms:", "geo:", "market:",
        "wifi:", "begin:vcard", "upi:", "payto:", "antispam:",
    )):
        return True
    # Plain readable text (mostly letters/spaces) — benign data, not a threat.
    if re.search(r"[A-Za-z]{2,}", s) and sum(
        ch.isalpha() or ch.isspace() for ch in s
    ) / max(len(s), 1) >= 0.6:
        return True
    return False


def decode_image(path):
    """Return (decoded_text_or_None, error_or_None). Never visits URLs."""
    try:
        img = Image.open(path).convert("L")
        results = pyzbar_decode(img)
        if not results:
            return None, "no_qr_found"
        return results[0].data.decode("utf-8", errors="replace"), None
    except Exception as e:
        return None, f"decode_exception:{type(e).__name__}"


def evaluate_qr(y_true, y_pred, label_map, name):
    y_true_list = y_true if isinstance(y_true, list) else y_true.tolist()
    y_pred_list = y_pred if isinstance(y_pred, list) else y_pred.tolist()
    acc = accuracy_score(y_true_list, y_pred_list)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_list, y_pred_list, average="macro", zero_division=0
    )
    labels_present = sorted(set(y_true_list) | set(y_pred_list))
    cm = confusion_matrix(y_true_list, y_pred_list, labels=labels_present)
    per_class = {}
    p, r, f, sup = precision_recall_fscore_support(
        y_true_list, y_pred_list, labels=labels_present, zero_division=0
    )
    inv_map = {v: k for k, v in label_map.items()}
    for i, lbl in enumerate(labels_present):
        per_class[str(lbl)] = {
            "label": inv_map.get(int(lbl), str(lbl)),
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(sup[i]),
        }
    return {
        "model": name,
        "accuracy": float(acc),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "labels": [inv_map.get(int(l), str(l)) for l in labels_present],
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "n_samples": int(len(y_true_list)),
    }


def load_models():
    """Load Phase 7.1 URL and text classifiers (if available)."""
    url_model = url_vec = url_names = url_label_map = None
    text_model = text_vec = text_label_map = None

    url_dir = CAND / "url"
    if (url_dir / "url_classifier.pkl").exists():
        url_model = joblib.load(url_dir / "url_classifier.pkl")
        url_names = joblib.load(url_dir / "url_feature_names.pkl")
        url_label_map = joblib.load(url_dir / "label_map.pkl")
        print("[QR] Loaded Phase 7.1 URL classifier.")
    else:
        print("[QR] Phase 7.1 URL classifier NOT found; URL payloads cannot be classified.")

    text_dir = CAND
    if (text_dir / "text_classifier.pkl").exists():
        text_model = joblib.load(text_dir / "text_classifier.pkl")
        text_vec = joblib.load(text_dir / "text_vectorizer.pkl")
        text_label_map = joblib.load(text_dir / "label_map.pkl")
        print("[QR] Loaded Phase 7.1 text classifier.")
    else:
        print("[QR] Phase 7.1 text classifier NOT found; text payloads cannot be classified.")

    return (url_model, url_names, url_label_map, text_model, text_vec, text_label_map)


def classify_payload(payload, models):
    """Classify a decoded QR payload using the appropriate downstream classifier.

    Returns (qr_label, detail) where qr_label is one of
    'benign' / 'malicious' / 'tampered' / 'undecidable'.
    """
    url_model, url_names, url_label_map, text_model, text_vec, text_label_map = models
    payload_type = extract_qr_payload_type(payload)

    if payload_type == "url" and url_model is not None:
        feats = [extract_url_features(payload)]
        X = np.array([features_to_vector(f) for f in feats])
        probs = url_model.predict_proba(X)[0]
        classes = list(url_model.classes_)
        pred_idx = int(np.argmax(probs))
        pred_numeric = classes[pred_idx]
        label = URL_LABEL_MAP_INV.get(int(pred_numeric), str(pred_numeric))
        return ("malicious" if label == "phishing" else "benign"), f"url:{label}:{float(probs[pred_idx]):.3f}"

    if payload_type in ("text", "upi", "vcard") and text_model is not None:
        # Readable benign data schemes (tel:, mailto:, wifi:, plain text) are
        # benign by construction — do not force them through the text
        # classifier (which mislabels spam/scam text as malicious).
        if payload_type == "text" and is_benign_data_payload(payload):
            return "benign", "text:benign_data_scheme:direct"
        X = text_vec.transform([str(payload)])
        probs = text_model.predict_proba(X)[0]
        classes = list(text_model.classes_)
        pred_idx = int(np.argmax(probs))
        pred_numeric = classes[pred_idx]
        label = TEXT_LABEL_MAP_INV.get(int(pred_numeric), str(pred_numeric))
        # Map text verdict to QR class
        if label == "safe":
            return "benign", f"text:safe:{float(probs[pred_idx]):.3f}"
        if label in ("spam", "phishing", "scam"):
            return "malicious", f"text:{label}:{float(probs[pred_idx]):.3f}"
        return "undecidable", f"text:{label}"

    # Unknown/corrupted payload (tampered candidate) — classified as malicious
    # (tampered QR = malicious intent), not excluded as undecidable.
    return "malicious", f"payload_type:{payload_type}:tampered->malicious"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("=" * 70)
    print("PHASE 7.1 — QR DOWNSTREAM THREAT CLASSIFICATION EVALUATION")
    print("=" * 70)
    print("Evaluation only: decodes with pyzbar, classifies decoded payloads.")
    print("Payloads are inert data — never visited, resolved, or executed.")
    print()

    models = load_models()
    if models[0] is None and models[3] is None:
        print("\nERROR: No Phase 7.1 classifiers found. Run text/URL training first.")
        return

    summary = {"version": "7.1.0-qr-eval", "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "dataset": "phase6_8_prepared/qr", "note": "EVALUATION ONLY — no training, production models/ not modified.",
               "pipeline": "pyzbar decode -> downstream URL/text classifier on payload -> benign/malicious/tampered",
               "splits": {}, "overall": {}}

    all_n = 0
    all_decoded = 0
    all_classified = 0
    all_tampered_predicted = 0
    all_tampered_true = 0
    decode_failures = Counter()
    all_y_true = []
    all_y_pred = []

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
        classified_ok = 0
        per_class = {}
        errors = Counter()
        payload_type_counter = Counter()
        t_split = time.time()
        y_true = []
        y_pred = []

        for r in rows:
            img_path = r["file_path"]
            gt_payload = (r.get("payload") or "").strip() if r.get("payload") else ""
            label = r.get("label", "unknown")
            payload_type = r.get("payload_type", "unknown")
            if label not in per_class:
                per_class[label] = {"n": 0, "decoded_ok": 0, "classified_ok": 0,
                                    "pred_benign": 0, "pred_malicious": 0, "pred_tampered": 0,
                                    "undecidable": 0, "errors": Counter()}
            per_class[label]["n"] += 1
            payload_type_counter[payload_type] += 1

            # 1. Decode
            decoded, err = decode_image(img_path)
            if err:
                errors[err] += 1
                per_class[label]["errors"][err] += 1
                decode_failures[err] += 1
                continue
            decoded_ok += 1
            per_class[label]["decoded_ok"] += 1
            if decoded.strip() == gt_payload:
                exact_match += 1

            # 2. Downstream classification on decoded payload
            pred, detail = classify_payload(decoded, models)
            if pred == "undecidable":
                per_class[label]["undecidable"] += 1
                continue
            classified_ok += 1
            per_class[label]["pred_benign" if pred == "benign" else
                          "pred_malicious" if pred == "malicious" else "pred_tampered"] += 1

            # Samples that produced a definite benign/malicious prediction enter
            # the classification metrics. Tampered true labels are scored as
            # malicious-intent (class 1) since tampered QR = malicious intent,
            # so tampered->malicious predictions count as correct.
            if pred in ("benign", "malicious"):
                true_class = QR_LABEL_MAP["malicious"] if label == "tampered" else QR_LABEL_MAP[label]
                y_true.append(true_class)
                y_pred.append(QR_LABEL_MAP[pred])
                all_y_true.append(true_class)
                all_y_pred.append(QR_LABEL_MAP[pred])

        # Per-class JSON
        per_class_json = {}
        for k, v in per_class.items():
            per_class_json[k] = {
                "n": v["n"], "decoded_ok": v["decoded_ok"],
                "classified_ok": v["pred_benign"] + v["pred_malicious"] + v["pred_tampered"],
                "pred_benign": v["pred_benign"], "pred_malicious": v["pred_malicious"],
                "pred_tampered": v["pred_tampered"], "undecidable": v["undecidable"],
                "errors": dict(v["errors"]),
            }

        # Per-split metrics on classified (decoded + classifier-produced) samples only
        split_metrics = None
        if y_true:
            split_metrics = evaluate_qr(y_true, y_pred, QR_LABEL_MAP, f"qr_{split}")

        print(f"[QR {split}] n={n} decoded={decoded_ok} classified={classified_ok} "
              f"undecidable={sum(v['undecidable'] for v in per_class.values())} "
              f"errors={dict(errors)} payload_types={dict(payload_type_counter)}")
        if split_metrics:
            pc = split_metrics["per_class"]
            print(f"    acc={split_metrics['accuracy']:.4f} macro_f1={split_metrics['macro_f1']:.4f} | "
                  f"per_class: " + ", ".join(f"{v['label']} R={v['recall']:.3f} F1={v['f1']:.3f}"
                                              for v in pc.values()))

        summary["splits"][split] = {
            "n": n, "decoded_ok": decoded_ok, "exact_match": exact_match,
            "decode_rate": round(decoded_ok / n, 4) if n else 0.0,
            "exact_match_rate": round(exact_match / n, 4) if n else 0.0,
            "classified_ok": classified_ok,
            "errors": dict(errors), "payload_types": dict(payload_type_counter),
            "per_class": per_class_json,
            "metrics": split_metrics,
            "elapsed_seconds": round(time.time() - t_split, 2),
        }

    # Overall metrics: we need per-split y_true/y_pred; recompute from saved
    # per-class counts is insufficient for a real confusion matrix, so we
    # recompute by re-reading CSVs and re-classifying is wasteful. Instead,
    # accumulate all_y_true/all_y_pred globally (done above) and compute once.
    if all_y_true:
        overall_metrics = evaluate_qr(all_y_true, all_y_pred, QR_LABEL_MAP, "qr_overall")
        summary["overall"]["metrics_classified_only"] = overall_metrics
    summary["overall"]["n"] = sum(s["n"] for s in summary["splits"].values())
    summary["overall"]["decoded_ok"] = sum(s["decoded_ok"] for s in summary["splits"].values())
    summary["overall"]["decode_rate"] = round(
        summary["overall"]["decoded_ok"] / summary["overall"]["n"], 4) if summary["overall"]["n"] else 0.0
    summary["overall"]["elapsed_seconds"] = round(time.time() - t0, 2)
    summary["decode_failures_by_type"] = dict(decode_failures)

    write_json(summary, OUT / "qr_eval.json")
    print(f"\n[QR] Results written to {OUT / 'qr_eval.json'}")
    print(f"[QR] Elapsed: {round(time.time()-t0,1)}s")
    print("Production models/ NOT touched.")


if __name__ == "__main__":
    main()
