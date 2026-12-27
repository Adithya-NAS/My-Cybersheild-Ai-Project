from pathlib import Path
from datetime import datetime
import ast
import shutil

root = Path(r"D:\my-app")
path = root / "backend/app/api/scan.py"
original = path.read_text(encoding="utf-8")

start = original.index("async def scan_image(")
end = original.index("    # Recommended actions", start)

section = original[start:end]

a = section.index("    # OCR text extraction")
b = section.index("    # Image CNN inference", a)

section = section[:a] + """    # Single OCR extraction
    extracted_text = ""
    all_indicators: List[ScanIndicator] = []
    all_urls: List[str] = []
    text_classification = None
    text_explanation = None
    url_results = []
    confirmed_malicious = False
    analysis_incomplete = False

    if analyze_text or extract_urls:
        try:
            from app.core.ocr_pipeline import extract_text_from_image
            extracted_text = await extract_text_from_image(content)
        except Exception:
            analysis_incomplete = True

    if analyze_text and extracted_text.strip():
        try:
            text_classification = await model_manager.classify_text(
                extracted_text, "auto"
            )
            all_indicators.extend([
                ScanIndicator(**ind)
                for ind in text_classification.indicators
            ])
            text_explanation = await model_manager.explain_text_async(
                extracted_text, "auto"
            )
        except Exception:
            analysis_incomplete = True

    if extract_urls and extracted_text.strip():
        from app.utils.helpers import extract_urls as find_urls
        all_urls = list(dict.fromkeys(
            find_urls(extracted_text)
        ))[:10]

    for url in all_urls:
        try:
            url_classification = await model_manager.classify_url(url)
            url_results.append(url_classification)
            all_indicators.extend([
                ScanIndicator(**ind)
                for ind in url_classification.indicators
            ])
        except Exception:
            analysis_incomplete = True

        try:
            intel_result = await threat_intel.check_url(url)
            if intel_result.is_malicious:
                confirmed_malicious = True
                all_indicators.append(ScanIndicator(
                    type="threat_intel",
                    description=f"URL flagged by {intel_result.source}",
                    severity=IndicatorSeverity.HIGH,
                    matched_value=url,
                    metadata={"source": intel_result.source},
                ))
        except Exception:
            analysis_incomplete = True

""" + section[b:]

a = section.index("    url_score = 0.0")
b = section.index("    image_cnn_score =", a)

section = section[:a] + """    url_score = max(
        (r.risk_score for r in url_results),
        default=0.0
    )
""" + section[b:]

a = section.index("    # Determine overall verdict.")

section = section[:a] + """    # CNN-primary evidence fusion
    if cnn_result and cnn_result.model_ready:
        risk_score = float(cnn_result.risk_score)
        confidence = float(cnn_result.confidence)

        if image_cnn_verdict == "high_risk":
            risk_score = max(risk_score, 0.71)
        else:
            # Unconfirmed supporting evidence triggers review.
            if text_ml_verdict in ("high_risk", "suspicious"):
                risk_score = max(risk_score, 0.5)

            if any(
                r.verdict in ("high_risk", "suspicious")
                for r in url_results
            ):
                risk_score = max(risk_score, 0.5)

    elif text_classification or url_results:
        risk_score = max(
            0.5,
            float(text_ml_score or 0.0),
            float(url_score)
        )
        confidence = 0.0
        analysis_incomplete = True

    else:
        risk_score = 0.5
        confidence = 0.0
        analysis_incomplete = True

    if confirmed_malicious:
        risk_score = max(risk_score, 0.95)

    if analysis_incomplete:
        risk_score = max(risk_score, 0.5)
        all_indicators.append(ScanIndicator(
            type="analysis_incomplete",
            description="Some analysis components were unavailable",
            severity=IndicatorSeverity.MEDIUM,
            matched_value=None,
        ))

    risk_score = min(1.0, max(0.0, risk_score))

    verdict = (
        "high_risk" if risk_score > 0.7
        else "suspicious" if risk_score > 0.3
        else "safe"
    )

"""

updated = original[:start] + section + original[end:]

# Syntax and scope verification
ast.parse(updated)

qr_marker = "async def scan_qr("
assert original.split(qr_marker, 1)[1] == (
    updated.split(qr_marker, 1)[1]
)

backup = root / "backups" / (
    "image_fusion_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)
backup.mkdir(parents=True, exist_ok=False)
shutil.copy2(path, backup / "scan.py")

path.write_text(updated, encoding="utf-8")

print("=" * 60)
print("IMAGE FUSION PATCH: PASS")
print("PYTHON SYNTAX: PASS")
print("QR FUNCTION UNCHANGED: PASS")
print("BACKUP:", backup)
print("NO MODEL RETRAINING")
print("NO DATASET CHANGES")
print("=" * 60)
