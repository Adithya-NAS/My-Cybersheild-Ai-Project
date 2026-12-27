#!/usr/bin/env python3
"""
Phase 7.1 — Image Model Evaluation (candidates only, read-only).

Evaluates EasyOCR OCR + downstream text classification on verified held-out
image splits (train/val/test). Uses ONLY verified_label as ground truth —
never the ambiguous pool (image_ambiguous_pool.csv, all ambiguous, NOT ground truth).

Pipeline per image:
  1. EasyOCR extracts text from the image.
  2. The extracted text is classified with the Phase 7.1 selected text
     classifier (logistic_regression class_weight=True) saved at
     models/candidates/phase7_1/.
  3. Map the 4-way text label (safe/spam/phishing/scam) to the 2-way image
     label (benign=0/phishing=1): any of {spam, phishing, scam} -> phishing;
     safe -> benign.
  4. Report per-class precision/recall/F1, confusion matrix, accuracy, macro F1,
     inference latency, plus OCR empty/failure rate.

Decoding failures (OCR returning empty text) are reported separately from
classification failures. Images are never visited/resolved as URLs; OCR is
purely local. Production models/ are NEVER touched.

No install needed: EasyOCR 1.7.2 already present in .venv and backend/.venv.
"""

import os
import re
import json
import time
import csv
from pathlib import Path
from collections import Counter
from io import BytesIO

import numpy as np
import pandas as pd
import joblib
import easyocr
from PIL import Image
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / "data" / "processed" / "phase6_8_training_ready"
TEXT_CAND = BASE / "models" / "candidates" / "phase7_1"
OUT = BASE / "models" / "candidates" / "phase7_1" / "image_eval"
SEED = 42

# Image label encoding (matches backend / phase 6.4 docs)
IMAGE_LABEL_MAP = {"benign": 0, "phishing": 1}

# Map 4-way text label -> 2-way image label
TEXT_TO_IMAGE = {
    "safe": "benign",
    "spam": "phishing",
    "phishing": "phishing",
    "scam": "phishing",
}

# Text label map for the text classifier (inverse lookup)
TEXT_LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}
TEXT_LABEL_MAP_INV = {v: k for k, v in TEXT_LABEL_MAP.items()}


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def evaluate_clf(y_true, y_pred, label_map, name):
    y_list = y_true if isinstance(y_true, list) else y_true.tolist()
    pred_list = y_pred if isinstance(y_pred, list) else y_pred.tolist()
    acc = accuracy_score(y_list, pred_list)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_list, pred_list, average="macro", zero_division=0
    )
    w_precision, w_recall, w_f1, _ = precision_recall_fscore_support(
        y_list, pred_list, average="weighted", zero_division=0
    )
    labels_present = sorted(set(y_list) | set(pred_list))
    cm = confusion_matrix(y_list, pred_list, labels=labels_present)
    per_class = {}
    p, r, f, sup = precision_recall_fscore_support(
        y_list, pred_list, labels=labels_present, zero_division=0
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
        "weighted_precision": float(w_precision),
        "weighted_recall": float(w_recall),
        "weighted_f1": float(w_f1),
        "labels": [inv_map.get(int(l), str(l)) for l in labels_present],
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "n_samples": int(len(y)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # Load the Phase 7.1 selected text classifier
    text_model_path = TEXT_CAND / "text_classifier.pkl"
    text_vectorizer_path = TEXT_CAND / "text_vectorizer.pkl"
    text_label_map_path = TEXT_CAND / "label_map.pkl"

    if not text_model_path.exists():
        raise SystemExit(f"Text classifier not found at {text_model_path}. "
                         "Run Phase 7.1 text training first.")

    print("[IMAGE] Loading text classifier (Phase 7.1 selected candidate) ...")
    text_model = joblib.load(text_model_path)
    text_vectorizer = joblib.load(text_vectorizer_path)
    text_label_map = joblib.load(text_label_map_path)
    inv_text_map = {v: k for k, v in text_label_map.items()}

    # Initialize EasyOCR reader (English + Hindi, local models, no download needed)
    print("[IMAGE] Initializing EasyOCR reader (en, hi) ...")
    reader = easyocr.Reader(["en", "hi"], gpu=False, verbose=False)
    print("[IMAGE] EasyOCR reader ready.")

    def ocr_image(abs_path):
        """Run EasyOCR on an image path; return (text, ok, latency_s)."""
        start = time.perf_counter()
        try:
            image = Image.open(abs_path)
            if image.mode != "RGB":
                image = image.convert("RGB")
            image_np = np.array(image)
            results = reader.readtext(image_np, detail=0, paragraph=True)
            latency = time.perf_counter() - start
            text = "\n".join(results) if results else ""
            text = re.sub(r"\s+", " ", text).strip()
            ok = len(text) > 0
            return text, ok, latency
        except Exception as e:
            latency = time.perf_counter() - start
            return "", False, latency

    def text_to_image_label(text_probs_classes, text_probs_values):
        """Map text classifier output to image label (benign/phishing)."""
        pred_idx = int(np.argmax(text_probs_values))
        pred_numeric = text_probs_classes[pred_idx]
        text_label = inv_text_map.get(int(pred_numeric), str(pred_numeric))
        image_label = TEXT_TO_IMAGE.get(text_label, "benign")
        return IMAGE_LABEL_MAP[image_label]

    results = {}

    for split in ["train", "val", "test"]:
        csv_path = PREP / "image" / f"image_{split}.csv"
        df = pd.read_csv(csv_path)
        print(f"\n[IMAGE] {split}: {len(df)} images")

        y_true = []
        y_pred = []
        ocr_ok = 0
        ocr_fail = 0
        total_ocr_latency = 0.0
        total_cls_latency = 0.0
        rows = []

        for _, row in df.iterrows():
            abs_path = row["abs_path"]
            verified_label = row["verified_label"]
            y_true.append(IMAGE_LABEL_MAP[verified_label])

            # OCR
            text, ocr_success, ocr_lat = ocr_image(abs_path)
            total_ocr_latency += ocr_lat
            if ocr_success:
                ocr_ok += 1
            else:
                ocr_fail += 1

            # Downstream text classification on OCR text
            start = time.perf_counter()
            if text:
                X = text_vectorizer.transform([text])
                probs = text_model.predict_proba(X)[0]
                pred_label = text_to_image_label(text_model.classes_, probs)
            else:
                # OCR empty: classify as benign (no signal) — recorded as OCR fail
                pred_label = IMAGE_LABEL_MAP["benign"]
            total_cls_latency += time.perf_counter() - start

            y_pred.append(pred_label)

            rows.append({
                "source": row.get("source", ""),
                "relative_image_path": row.get("relative_image_path", ""),
                "verified_label": verified_label,
                "true_encoded": IMAGE_LABEL_MAP[verified_label],
                "ocr_text": text,
                "ocr_success": ocr_success,
                "predicted_image_label": ("phishing" if pred_label == 1 else "benign"),
                "pred_encoded": pred_label,
            })

        metrics = evaluate_clf(y_true, y_pred, IMAGE_LABEL_MAP, f"image_{split}")
        metrics["ocr_ok"] = ocr_ok
        metrics["ocr_fail"] = ocr_fail
        metrics["ocr_fail_rate"] = float(ocr_fail / len(df)) if len(df) else 0.0
        metrics["avg_ocr_latency_s"] = float(total_ocr_latency / len(df)) if len(df) else 0.0
        metrics["avg_cls_latency_s"] = float(total_cls_latency / len(df)) if len(df) else 0.0
        metrics["n_images"] = int(len(df))
        results[split] = metrics

        # Save per-image predictions
        preds_path = OUT / f"image_{split}_predictions.csv"
        with open(preds_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys() if rows else [])
            if rows:
                writer.writeheader()
                writer.writerows(rows)

        print(f"  accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
              f"ocr_ok={ocr_ok} ocr_fail={ocr_fail} (fail_rate={metrics['ocr_fail_rate']:.4f})")
        print(f"  per_class: " + ", ".join(
            f"{v['label']} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f}"
            for v in metrics["per_class"].values()))

    # Summary
    summary = {
        "version": "7.1.0-image-eval",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "phase6_8_prepared (verified_label only)",
        "note": "EVALUATION ONLY — no training, no model modification. Ambiguous pool NOT used.",
        "pipeline": "EasyOCR (en, hi) -> Phase 7.1 text classifier (logistic_regression class_weight=True) -> benign/phishing",
        "text_to_image_map": TEXT_TO_IMAGE,
        "results": results,
    }
    write_json(summary, OUT / "image_eval.json")

    print("\n======================================================================")
    print("PHASE 7.1 IMAGE EVALUATION COMPLETE")
    print("======================================================================")
    for split, m in results.items():
        print(f"{split:5s} acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
              f"ocr_fail_rate={m['ocr_fail_rate']:.4f} n={m['n_images']}")
    print(f"Results saved to: {OUT}")
    print("Production models/ NOT touched.")


if __name__ == "__main__":
    main()
