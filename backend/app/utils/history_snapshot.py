"""Versioned, non-migrating history metadata; only original model values."""
from typing import Any

SNAPSHOT_KEY = "__cs_history_result_v1"
FIELDS = {
    "probabilities", "ocr_text_detected", "text_ml_score", "text_ml_verdict",
    "url_score", "image_cnn_score", "image_cnn_verdict", "image_cnn_probabilities",
    "image_cnn_enabled", "qr_model_confidence", "qr_model_probabilities",
    "qr_model_verdict", "primary_qr_index",
}
QR_FIELDS = {
    "index", "type", "verdict", "risk_score", "qr_model_confidence",
    "qr_model_probabilities", "qr_model_verdict",
}

def pack_history_metadata(result: Any) -> dict:
    """Persist exact metrics in reserved JSON metadata, no duplicate raw inputs."""
    raw = result.model_dump(mode="json", exclude_none=True)
    details = {k: raw[k] for k in FIELDS if k in raw}
    exp = raw.get("explanation")
    if isinstance(exp, dict):
        details["explanation"] = {
            k: exp[k] for k in ("predicted_class", "confidence") if k in exp
        }
    if isinstance(raw.get("qr_codes"), list):
        # The existing extracted_text/indicators already store original data.
        # Retain exact per-code type and metrics without duplicating QR credentials.
        details["qr_codes"] = [
            {**{k: row[k] for k in QR_FIELDS if k in row}, "payload": ""}
            for row in raw["qr_codes"] if isinstance(row, dict)
        ]
    domain = dict(raw.get("domain_info") or {})
    domain[SNAPSHOT_KEY] = details
    return domain

def unpack_history_metadata(value: Any) -> tuple[dict | None, dict, bool]:
    domain = dict(value) if isinstance(value, dict) else {}
    snapshot = domain.pop(SNAPSHOT_KEY, None)
    present = isinstance(snapshot, dict)
    allowed = FIELDS | {"explanation", "qr_codes"}
    details = {k: v for k, v in snapshot.items() if k in allowed} if present else {}
    return domain or None, details, present

def input_preview(scan: Any) -> str:
    text = scan.extracted_text
    if scan.scan_type == "qr" and isinstance(text, str):
        if text.strip().lower().startswith(("wifi:", "upi://")) or " | " in text:
            return "QR payload (hidden in history preview)"
    if scan.scan_type == "url" and not text:
        urls = scan.extracted_urls_json or []
        text = urls[0] if urls and isinstance(urls[0], str) else None
    return text[:100] if text else "N/A"
