"""
Scan API endpoints - Core scanning functionality for all 4 scan types.
"""
import hashlib
import time
import uuid
from datetime import datetime, timezone
from typing import List, Optional

import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, Request, status
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.api import router as api_router
from app.config import settings
from app.database import get_async_session
from app.api.accounts import Identity, require_user
from app.models.scan_history import ScanHistory
from app.utils.history_snapshot import pack_history_metadata
from app.schemas.scan import (
    TextScanRequest,
    URLScanRequest,
    ScanResult,
    ScanType,
    Verdict,
    DomainInfo,
    ScanIndicator,
    IndicatorSeverity,
    Explanation,
    MLFeatureContribution,
)
from app.schemas.common import ErrorResponse
from app.core.image_cnn import get_image_cnn
from app.core.ml_models import get_model_manager
from app.core.qr_decoder import detect_qr_code_type
from app.services.threat_intel import ThreatIntelService
from app.services.domain_analyzer import DomainAnalyzer
from slowapi import Limiter
from slowapi.util import get_remote_address

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/scan", tags=["Scan"])

# Services
threat_intel = ThreatIntelService()
domain_analyzer = DomainAnalyzer()

# Rate limiter
limiter = Limiter(key_func=get_remote_address)


def compute_input_hash(input_data: str) -> str:
    """Compute SHA256 hash of input for deduplication."""
    return hashlib.sha256(input_data.encode()).hexdigest()


def map_verdict_to_enum(verdict: str) -> Verdict:
    """Map string verdict to Verdict enum."""
    mapping = {
        "safe": Verdict.SAFE,
        "suspicious": Verdict.SUSPICIOUS,
        "high_risk": Verdict.HIGH_RISK,
    }
    return mapping.get(verdict, Verdict.SUSPICIOUS)


async def save_scan_history(
    db: AsyncSession,
    scan_type: ScanType,
    input_hash: str,
    result: ScanResult,
    user_id: Optional[uuid.UUID] = None,
) -> ScanHistory:
    """Save scan result to history."""
    scan_record = ScanHistory(
        id=uuid.UUID(str(result.scan_id)),
        user_id=user_id,
        scan_type=scan_type.value,
        input_hash=input_hash,
        verdict=result.verdict.value,
        risk_score=result.risk_score,
        confidence=result.confidence,
        indicators_json=[ind.model_dump() for ind in result.indicators],
        extracted_text=result.extracted_text,
        extracted_urls_json=result.extracted_urls,
        domain_info_json=pack_history_metadata(result),
        recommended_actions_json=result.recommended_actions,
        processing_time_ms=result.processing_time_ms,
    )
    db.add(scan_record)
    await db.flush()
    return scan_record


# ============================================================
# Text Scan
# ============================================================


def _resolve_text_url_risk(classification, threat_indicators, scan_kind):
    """TEXT_URL_RISK_FUSION_V1: final policy risk is separate from model probabilities."""
    import math
    score = classification.risk_score
    valid = isinstance(score, (int, float)) and math.isfinite(score) and 0 <= score <= 1
    available = bool(classification.probabilities) and valid
    contributions = {"model_risk": float(score)} if valid else {}
    if not available:
        contributions["unavailable_policy"] = 0.5
    # Preserve existing model severity if the model's own score is inconsistent.
    if classification.verdict == "high_risk":
        contributions["model_verdict_floor"] = 0.71
    elif classification.verdict == "suspicious":
        contributions["model_verdict_floor"] = 0.31
    # Same positive threat-intelligence policy floor already used by QR.
    if threat_indicators:
        contributions["positive_threat_intel_policy"] = 0.9
    # Existing composite rules are cautionary, not confirmed phishing.
    # Never escalate isolated keywords or ordinary promotional messages.
    if scan_kind == "text":
        for indicator in classification.indicators:
            if isinstance(indicator, dict):
                kind, severity = indicator.get("type"), indicator.get("severity")
            else:
                kind, severity = getattr(indicator,"type",None), getattr(indicator,"severity",None)
            if kind == "hybrid_text_evidence" and getattr(severity,"value",severity) == "high":
                contributions["composite_text_rule_policy"] = 0.5
                break
    final_risk = max(contributions.values())
    final_verdict = "high_risk" if final_risk > 0.7 else "suspicious" if final_risk > 0.3 else "safe"
    drivers = [key for key,value in contributions.items() if math.isclose(value, final_risk, rel_tol=0, abs_tol=1e-12)]
    labels = {"model_risk":"Original model risk", "unavailable_policy":"Unavailable-model precaution",
              "model_verdict_floor":"Original model verdict minimum", "positive_threat_intel_policy":"Positive threat intelligence policy",
              "composite_text_rule_policy":"Composite text warning policy"}
    # Scores in this explanation are policy risk values, not new model probabilities.
    indicator = ScanIndicator(
        type="text_url_risk_breakdown",
        description="Final risk is the highest evaluated score. " +
                    "; ".join(f"{labels[key]}: {value:.1%}" for key,value in contributions.items()) +
                    f". Highest: {', '.join(labels[key] for key in drivers)}.",
        severity=IndicatorSeverity.HIGH if final_verdict == "high_risk" else
                 IndicatorSeverity.MEDIUM if final_verdict == "suspicious" else IndicatorSeverity.LOW,
        matched_value=None,
        metadata={"model_available": available,"contributions":contributions,"dominant_sources":drivers,
                  "overall_risk_score":final_risk,"overall_verdict":final_verdict,"rule":"max"},
    )
    return final_verdict, final_risk, indicator

@router.post(
    "/text",
    response_model=ScanResult,
    status_code=status.HTTP_200_OK,
    summary="Scan text message",
    description="Analyze text message for spam, phishing, scam, and fraud",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        422: {"model": ErrorResponse, "description": "Validation error"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
    },
)
async def scan_text(
    request: TextScanRequest,
    db: AsyncSession = Depends(get_async_session),
    current_user: Identity = Depends(require_user),
) -> ScanResult:
    """
    Scan a text message for threats.

    Detects:
    - Spam messages
    - Phishing attempts
    - Fake bank alerts
    - OTP fraud
    - Lottery/prize scams
    - Fake job offers
    - Impersonation scams
    - Suspicious payment requests
    - Multi-language (English, Hindi, Kannada, mixed)
    """
    start_time = time.perf_counter()
    model_manager = get_model_manager()

    # Compute input hash
    input_hash = compute_input_hash(request.text)

    # Check for recent duplicate (optional optimization)
    # existing = await db.execute(
    #     select(ScanHistory).where(
    #         ScanHistory.input_hash == input_hash,
    #         ScanHistory.scan_type == ScanType.TEXT.value,
    #         ScanHistory.created_at > func.now() - func.interval('1 hour')
    #     )
    # )
    # if existing.scalar_one_or_none():
    #     return existing.scalar_one_or_none().to_result()

    # Classify text
    classification = await model_manager.classify_text(
        text=request.text,
        language=request.language.value,
    )

    # Check threat intelligence for any URLs in text
    from app.utils.helpers import extract_urls
    urls = extract_urls(request.text)
    threat_indicators = []

    for url in urls[:5]:  # Limit to 5 URLs
        try:
            intel_result = await threat_intel.check_url(url)
            if intel_result.is_malicious:
                threat_indicators.append(ScanIndicator(
                    type="threat_intel",
                    description=f"URL flagged by {intel_result.source}: {intel_result.threat_type}",
                    severity=IndicatorSeverity.HIGH,
                    matched_value=url,
                    metadata={"source": intel_result.source, "confidence": intel_result.confidence},
                ))
        except Exception:
            pass  # Non-blocking

    # Combine indicators
    all_indicators = classification.indicators + threat_indicators
    final_verdict, final_risk, risk_indicator = _resolve_text_url_risk(classification, threat_indicators, "text")
    all_indicators.append(risk_indicator)

    # Generate explanation
    explanation = await model_manager.explain_text_async(request.text, request.language.value)
    # Convert to Explanation model
    explanation_model = Explanation(
        ml_explanation=[MLFeatureContribution(**c) for c in explanation.get("ml_explanation", [])],
        rule_explanation=[ScanIndicator(**ind) for ind in explanation.get("rule_explanation", [])],
        threat_intel_explanation=threat_indicators,
        predicted_class=explanation.get("predicted_class"),
        confidence=explanation.get("confidence", 0.0),
        shap_available=explanation.get("shap_available", False),
    )

    # Build domain info if URLs present
    domain_info = None
    if urls:
        primary_url = urls[0]
        try:
            domain_data = await domain_analyzer.analyze(primary_url)
            domain_info = DomainInfo(**domain_data)
        except Exception:
            pass

    # Determine recommended actions
    recommended_actions = _get_recommended_actions(final_verdict, final_risk, urls)

    processing_time_ms = int((time.perf_counter() - start_time) * 1000)

    result = ScanResult(
        scan_id=str(uuid.uuid4()),
        scan_type=ScanType.TEXT,
        verdict=map_verdict_to_enum(final_verdict),
        risk_score=final_risk,
        confidence=classification.confidence,
        probabilities=classification.probabilities,
        indicators=all_indicators,
        extracted_text=request.text if len(request.text) < 1000 else request.text[:1000] + "...",
        extracted_urls=urls,
        domain_info=domain_info,
        recommended_actions=recommended_actions,
        timestamp=datetime.now(timezone.utc),
        processing_time_ms=processing_time_ms,
        explanation=explanation_model,
    )

    # Save to history
    await save_scan_history(db, ScanType.TEXT, input_hash, result, user_id=current_user.id)
    await db.commit()

    return result


# ============================================================
# URL Scan
# ============================================================

@router.post(
    "/url",
    response_model=ScanResult,
    status_code=status.HTTP_200_OK,
    summary="Scan URL",
    description="Analyze URL for phishing, malware, and suspicious characteristics",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid URL"},
        422: {"model": ErrorResponse, "description": "Validation error"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
    },
)
async def scan_url(
    request: URLScanRequest,
    db: AsyncSession = Depends(get_async_session),
    current_user: Identity = Depends(require_user),
) -> ScanResult:
    """
    Scan a URL for threats.

    Analyzes:
    - Lexical features (length, entropy, special chars, subdomains)
    - Domain reputation (age, registrar, SSL, hosting)
    - Threat intelligence (VirusTotal, Google Safe Browsing, etc.)
    - Redirect chain (if follow_redirects=True, SSRF protected)
    - Typosquatting detection
    - URL shortener detection
    """
    start_time = time.perf_counter()
    model_manager = get_model_manager()
    url_str = str(request.url)

    # Compute input hash
    input_hash = compute_input_hash(url_str)

    # Classify URL
    classification = await model_manager.classify_url(url_str)

    # Threat intelligence check
    threat_indicators = []
    try:
        intel_result = await threat_intel.check_url(url_str)
        if intel_result.is_malicious:
            threat_indicators.append(ScanIndicator(
                type="threat_intel",
                description=f"URL flagged by {intel_result.source}: {intel_result.threat_type}",
                severity=IndicatorSeverity.HIGH,
                matched_value=url_str,
                metadata={"source": intel_result.source, "confidence": intel_result.confidence},
            ))
    except Exception:
        pass

    # Domain analysis
    domain_info = None
    try:
        domain_data = await domain_analyzer.analyze(url_str, follow_redirects=request.follow_redirects)
        domain_info = DomainInfo(**domain_data)

        # Add domain-based indicators
        if domain_data.get("age_days") is not None and domain_data["age_days"] < 30:
            classification.indicators.append(ScanIndicator(
                type="domain_age",
                description=f"Domain is very new ({domain_data['age_days']} days old)",
                severity=IndicatorSeverity.HIGH if domain_data["age_days"] < 7 else IndicatorSeverity.MEDIUM,
                matched_value=f"{domain_data['age_days']} days",
            ))

        if not domain_data.get("ssl_valid", True):
            classification.indicators.append(ScanIndicator(
                type="ssl_invalid",
                description="SSL certificate is invalid or missing",
                severity=IndicatorSeverity.MEDIUM,
                matched_value=domain_data.get("domain", ""),
            ))

    except Exception:
        pass

    # Combine indicators
    all_indicators = classification.indicators + threat_indicators
    final_verdict, final_risk, risk_indicator = _resolve_text_url_risk(classification, threat_indicators, "url")
    all_indicators.append(risk_indicator)

    # Generate explanation
    explanation = await model_manager.explain_url_async(url_str)
    # Convert to Explanation model
    explanation_model = Explanation(
        ml_explanation=[MLFeatureContribution(**c) for c in explanation.get("ml_explanation", [])],
        rule_explanation=[ScanIndicator(**ind) for ind in explanation.get("rule_explanation", [])],
        threat_intel_explanation=threat_indicators,
        predicted_class=explanation.get("predicted_class"),
        confidence=explanation.get("confidence", 0.0),
        shap_available=explanation.get("shap_available", False),
    )

    # Recommended actions
    recommended_actions = _get_recommended_actions(final_verdict, final_risk, [url_str])

    processing_time_ms = int((time.perf_counter() - start_time) * 1000)

    result = ScanResult(
        scan_id=str(uuid.uuid4()),
        scan_type=ScanType.URL,
        verdict=map_verdict_to_enum(final_verdict),
        risk_score=final_risk,
        confidence=classification.confidence,
        probabilities=classification.probabilities,
        indicators=all_indicators,
        extracted_text=None,
        extracted_urls=[url_str],
        domain_info=domain_info,
        recommended_actions=recommended_actions,
        timestamp=datetime.now(timezone.utc),
        processing_time_ms=processing_time_ms,
        explanation=explanation_model,
    )

    # Save to history
    await save_scan_history(db, ScanType.URL, input_hash, result, user_id=current_user.id)
    await db.commit()

    return result


# ============================================================
# Image Scan
# ============================================================

@router.post(
    "/image",
    response_model=ScanResult,
    status_code=status.HTTP_200_OK,
    summary="Scan image/screenshot",
    description="Upload and analyze image for scam content, extract text via OCR, detect URLs",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid file"},
        413: {"model": ErrorResponse, "description": "File too large"},
        422: {"model": ErrorResponse, "description": "Validation error"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
    },
)
async def scan_image(
    file: UploadFile = File(..., description="Image file (JPEG, PNG, WebP, BMP)"),
    extract_urls: bool = Form(default=True, description="Extract and analyze URLs from image"),
    analyze_text: bool = Form(default=True, description="Run text classifier on extracted text"),
    db: AsyncSession = Depends(get_async_session),
    current_user: Identity = Depends(require_user),
) -> ScanResult:
    """CYBERSHIELD_FROZEN_IMAGE_V1: isolated frozen multimodal candidate."""
    import asyncio
    import math
    from app.core import image_fusion_bridge
    start_time = time.perf_counter()
    await _validate_upload_file(file)
    content = await file.read()
    input_hash = hashlib.sha256(content).hexdigest()
    inference = await image_fusion_bridge.classify_image(content)
    if inference.get("status") == "invalid_image":
        raise HTTPException(status_code=400, detail="Invalid or unsupported image")
    available = inference.get("status") == "ok"
    all_indicators = []
    probabilities = None
    legacy_probabilities = None
    evidence_verdict = None
    evidence_score = None
    text_score = None
    text_verdict = None
    url_score = 0.0
    ocr_detected = False
    confidence = 0.0
    risk_score = 0.5
    image_policy_score = risk_score
    url_scored_count = 0
    url_analysis_incomplete = False
    text_analysis_incomplete = False
    url_failed_count = 0
    url_attempted_count = 0
    all_indicators.append(ScanIndicator(
        type="image_demo_limitations",
        description="College demonstration candidate. Quality gate failed; Zenodo phishing recall 29.11%. A legitimate prediction does not establish safety.",
        severity=IndicatorSeverity.MEDIUM,
        matched_value=None,
    ))
    if available:
        p = float(inference["phishing"])
        q = float(inference["legitimate"])
        prediction = inference["prediction"]
        probabilities = {"phishing": p, "legitimate": q}
        # Legacy UI field uses 'safe' for the negative class; it is not a safety verdict.
        legacy_probabilities = {"phishing": p, "safe": q}
        evidence_score = p
        evidence_verdict = "high_risk" if prediction == "phishing" else "suspicious"
        risk_score = max(0.71, p) if prediction == "phishing" else 0.5
        image_policy_score = risk_score
        confidence = p if prediction == "phishing" else 0.0
        text = inference["ocr_text"]
        ocr_detected = bool(text.strip())
        all_indicators.append(ScanIndicator(
            type="image_fusion_candidate",
            description=f"Frozen model prediction: {prediction}. Phishing score {p:.4f}; legitimate score {q:.4f}. Scores are model outputs, not verified safety.",
            severity=IndicatorSeverity.HIGH if prediction == "phishing" else IndicatorSeverity.MEDIUM,
            matched_value=prediction,
            metadata={"threshold": image_fusion_bridge.THRESHOLD, "ocr_status": inference["ocr_status"],
                      "production_approved": False, "model_prediction": prediction},
        ))
        # Optional supporting models are local only. Never fetch extracted URLs.
        # Raw OCR and extracted URL strings are intentionally not written to history.
        manager = get_model_manager()
        if analyze_text and ocr_detected:
            try:
                classification = await asyncio.wait_for(manager.classify_text(text[:5000], "auto"), timeout=15)
                score = float(classification.risk_score)
                if not classification.probabilities or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Text model unavailable")
                text_score = score
                text_verdict = classification.verdict
                risk_score = max(risk_score, score)
                all_indicators.append(ScanIndicator(
                    type="image_supporting_text",
                    description="Local text model provided additional evidence.",
                    severity=IndicatorSeverity.MEDIUM, matched_value=None,
                ))
            except Exception:
                text_analysis_incomplete = True
                all_indicators.append(ScanIndicator(type="image_supporting_text_unavailable",
                    description="Optional text analysis unavailable.", severity=IndicatorSeverity.MEDIUM, matched_value=None))
        if extract_urls and ocr_detected:
            try:
                from app.utils.helpers import extract_urls as find_urls
                from urllib.parse import urlsplit
                for url in list(dict.fromkeys(find_urls(text[:20000])))[:5]:
                    # IMAGE_ENGINEERING_V2: isolate individual failures, keep later evidence.
                    url_attempted_count += 1
                    try:
                        url = str(url)
                        if url.lower().startswith("www."):
                            url = "https://" + url
                        parts = urlsplit(url)
                        if parts.scheme.lower() not in ("http","https") or not parts.hostname or parts.username or parts.password:
                            continue
                        classification = await asyncio.wait_for(manager.classify_url(url), timeout=10)
                        score = float(classification.risk_score)
                        if not classification.probabilities or not math.isfinite(score) or not 0 <= score <= 1:
                            raise ValueError("URL model unavailable")
                        url_score = max(url_score, score)
                        url_scored_count += 1
                        risk_score = max(risk_score, url_score)
                    except Exception:
                        url_failed_count += 1
                        url_analysis_incomplete = True
            except Exception:
                url_analysis_incomplete = True
            if url_analysis_incomplete:
                all_indicators.append(ScanIndicator(type="image_supporting_url_unavailable",
                    description="Optional local URL analysis incomplete; completed URLs retained.", severity=IndicatorSeverity.MEDIUM, matched_value=None))
        if not ocr_detected:
            all_indicators.append(ScanIndicator(type="image_ocr_empty",
                description="OCR returned no text. Visual evidence alone does not establish safety.",
                severity=IndicatorSeverity.MEDIUM, matched_value=None))
    else:
        all_indicators.append(ScanIndicator(
            type="image_fusion_unavailable",
            description="Frozen image model or OCR unavailable. Safety not verified; retry later.",
            severity=IndicatorSeverity.MEDIUM, matched_value=None,
        ))
    verdict = "high_risk" if risk_score > 0.7 else "suspicious"
    # IMAGE_RISK_BREAKDOWN_V1: explain actual scores, never invent evidence.
    components = {"image_policy": image_policy_score}
    if text_score is not None:
        components["ocr_text"] = text_score
    if url_scored_count:
        components["ocr_url"] = url_score
    dominant = [key for key, value in components.items()
                if math.isclose(value, risk_score, rel_tol=0.0, abs_tol=1e-12)]
    labels = {"image_policy": "Image policy", "ocr_text": "OCR text model", "ocr_url": "Local URL model"}
    all_indicators.append(ScanIndicator(
        type="image_risk_breakdown",
        description=("Final risk is the maximum of evaluated scores. " +
                     "; ".join(f"{labels[k]}: {v:.1%}" for k,v in components.items()) +
                     f". Final risk: {risk_score:.1%}. Driver: " +
                     ", ".join(labels[k] for k in dominant) + "."),
        severity=IndicatorSeverity.HIGH if verdict == "high_risk" else IndicatorSeverity.MEDIUM,
        matched_value=None,
        metadata={"rule": "max", "image_policy_score": image_policy_score,
                  "text_score": text_score, "url_score": url_score if url_scored_count else None,
                  "url_scored_count": url_scored_count, "url_analysis_incomplete": url_analysis_incomplete,
                  "text_analysis_incomplete": text_analysis_incomplete,
                  "url_attempted_count": url_attempted_count, "url_failed_count": url_failed_count,
                  "overall_risk_score": risk_score, "dominant_sources": dominant},
    ))
    if evidence_verdict != verdict:
        confidence = 0.0
    actions = [
        "Do not treat a legitimate model prediction as proof of safety.",
        "Verify unexpected requests through official channels; scan any URL or text separately.",
        "Never provide passwords or payment details solely on the basis of an image scan.",
        "Raw OCR text and URLs are not stored in image scan history or returned by this endpoint.",
    ]
    result = ScanResult(
        scan_id=str(uuid.uuid4()), scan_type=ScanType.IMAGE,
        verdict=map_verdict_to_enum(verdict), risk_score=risk_score, confidence=confidence,
        probabilities=probabilities, indicators=all_indicators,
        explanation=None, extracted_text=None, extracted_urls=[], domain_info=None,
        recommended_actions=actions, timestamp=datetime.now(timezone.utc),
        processing_time_ms=int((time.perf_counter()-start_time)*1000),
        ocr_text_detected=ocr_detected, text_ml_score=text_score, text_ml_verdict=text_verdict,
        url_score=url_score, image_cnn_score=evidence_score, image_cnn_verdict=evidence_verdict,
        image_cnn_probabilities=legacy_probabilities, image_cnn_enabled=True,
    )
    await save_scan_history(db, ScanType.IMAGE, input_hash, result, user_id=current_user.id)
    await db.commit()
    return result


# ============================================================
# QR Code Scan
# ============================================================

@router.post(
    "/qr",
    response_model=ScanResult,
    status_code=status.HTTP_200_OK,
    summary="Scan QR code",
    description="Analyze QR code from uploaded image or decoded data",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid QR code"},
        413: {"model": ErrorResponse, "description": "File too large"},
        422: {"model": ErrorResponse, "description": "Validation error"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
    },
)
@limiter.limit("10/minute")
async def scan_qr(
    request: Request,
    file: Optional[UploadFile] = File(None, description="QR code image file"),
    decoded_data: Optional[str] = Form(None, description="Pre-decoded QR data (for mobile app)"),
    deep_scan: str = Form(default="true", description="Perform deep scan with threat intelligence (true/false)"),
    multi_scan: str = Form(default="true", description="Scan all QR codes in image (for multi-QR images) (true/false)"),
    db: AsyncSession = Depends(get_async_session),
    current_user: Identity = Depends(require_user),
) -> ScanResult:
    """
    Scan a QR code for threats.

    Accepts either:
    - Image file upload (web)
    - Pre-decoded data string (mobile app with camera)

    Analyzes:
    - Decoded payload (URL, UPI, text, contact, WiFi, etc.)
    - URL analysis if payload is a link
    - UPI payment validation
    - Text classification if payload is text
    """
    # Convert string form parameters to boolean (FastAPI Form with bool doesn't parse "true"/"false" strings from multipart)
    deep_scan_bool = deep_scan.lower() == "true"
    multi_scan_bool = multi_scan.lower() == "true"

    start_time = time.perf_counter()
    model_manager = get_model_manager()

    # Get QR payload(s)
    qr_payloads = []
    all_qr_codes_info = []

    if decoded_data:
        qr_payload = decoded_data.strip()
        if not qr_payload:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="QR code contains no data",
            )
        qr_payloads = [qr_payload]
        input_hash = compute_input_hash(qr_payload)
        all_qr_codes_info = [{"data": qr_payload, "index": 0}]
    elif file:
        await _validate_upload_file(file)
        content = await file.read()
        input_hash = hashlib.sha256(content).hexdigest()

        # Decode QR codes based on multi_scan parameter
        try:
            from app.core.qr_decoder import decode_qr_code, decode_multiple_qr_codes
            if multi_scan_bool:
                # Decode all QR codes in the image
                decoded_qrs = await decode_multiple_qr_codes(content)
                if not decoded_qrs:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="No QR codes found in image",
                    )
                qr_payloads = [qr["data"] for qr in decoded_qrs]
                all_qr_codes_info = decoded_qrs
            else:
                # Decode only the first QR code (original behavior)
                qr_payload = await decode_qr_code(content)
                qr_payloads = [qr_payload]
                all_qr_codes_info = [{"data": qr_payload, "index": 0}]
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Failed to decode QR code",
            )
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either file or decoded_data must be provided",
        )

    if not qr_payloads:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="QR code contains no data",
        )

    for payload in qr_payloads:
        if not payload or not payload.strip():
            raise HTTPException(
                status_code=400,
                detail="QR code contains no data",
            )
        if len(payload) > 5000:
            raise HTTPException(
                status_code=413,
                detail="QR payload exceeds 5000 characters",
            )

    # Process each QR payload
    all_indicators: List[ScanIndicator] = []
    all_urls: List[str] = []
    domain_info = None
    combined_payload = " | ".join(qr_payloads)  # For summary display
    all_qr_indicators = []  # Track indicators per QR code
    all_qr_explanations = []  # Track explanations per QR code

    # Analyze each QR payload
    from app.utils.helpers import extract_urls, detect_upi_payload, parse_upi_payload

    for idx, qr_payload in enumerate(qr_payloads):
        qr_indicators = []
        qr_urls = []
        qr_upi_info = None
        qr_explanation = None

        blocked_schemes = (
            "javascript:", "data:", "vbscript:",
            "mocha:", "livescript:",
        )

        scheme_check = "".join(
            ch for ch in qr_payload.strip().lower()
            if ch not in "\t\r\n"
        )

        blocked = scheme_check.startswith(blocked_schemes)
        qr_url_risk = 0.0

        if blocked:
            qr_indicators.append(ScanIndicator(
                type="unsafe_scheme",
                description="Unsafe QR payload scheme blocked",
                severity=IndicatorSeverity.HIGH,
                matched_value=qr_payload[:100],
                metadata={"qr_index": idx},
            ))
            urls = []
        else:
            urls = [
                "https://" + url
                if url.lower().startswith("www.")
                else url
                for url in extract_urls(qr_payload)
            ]

        qr_urls.extend(urls)
        all_urls.extend(urls)

        # Check for UPI
        if detect_upi_payload(qr_payload):
            qr_upi_info = parse_upi_payload(qr_payload)
            qr_indicators.append(ScanIndicator(
                type="upi_payment",
                description=f"QR code #{idx+1} contains UPI payment request",
                severity=IndicatorSeverity.MEDIUM,
                matched_value=qr_payload[:100],
                metadata={"qr_index": idx, **qr_upi_info},
            ))

            # Validate UPI
            if qr_upi_info.get("amount") and float(qr_upi_info["amount"]) > 50000:
                qr_indicators.append(ScanIndicator(
                    type="high_value_upi",
                    description=f"High value UPI request in QR #{idx+1}: ₹{qr_upi_info['amount']}",
                    severity=IndicatorSeverity.HIGH,
                    matched_value=qr_upi_info["amount"],
                    metadata={"qr_index": idx},
                ))

        # Normalize www. to https:// and block unsafe URL schemes
        SCHEMES_TO_BLOCK = ['javascript:', 'data:', 'vbscript:', 'mocha:', 'livescript:']

        for url in urls[:3]:
            # Normalize www. to https://
            url_to_analyze = url
            if url_to_analyze.lower().startswith('www.'):
                url_to_analyze = 'https://' + url_to_analyze

            # Block unsafe schemes
            unsafe_scheme = next((s for s in SCHEMES_TO_BLOCK if url_to_analyze.lower().startswith(s)), None)
            if unsafe_scheme:
                qr_indicators.append(ScanIndicator(
                    type="unsafe_scheme",
                    description=f"Unsafe URL scheme blocked: {unsafe_scheme}",
                    severity=IndicatorSeverity.HIGH,
                    matched_value=url,
                    metadata={"qr_index": idx},
                ))
                continue  # Skip further analysis of blocked scheme

            url_classification = await model_manager.classify_url(url_to_analyze)
            qr_url_risk = max(
                qr_url_risk,
                url_classification.risk_score,
            )
            qr_indicators.extend([ScanIndicator(**ind) for ind in url_classification.indicators])

            # Domain analysis (use first URL's domain info)
            if domain_info is None:
                try:
                    domain_data = await domain_analyzer.analyze(url_to_analyze)
                    domain_info = DomainInfo(**domain_data)
                except Exception:
                    pass

            # Threat intel
            try:
                intel_result = await threat_intel.check_url(url_to_analyze)
                if intel_result.is_malicious:
                    qr_indicators.append(ScanIndicator(
                        type="threat_intel",
                        description=f"QR #{idx+1} destination flagged by {intel_result.source}",
                        severity=IndicatorSeverity.HIGH,
                        matched_value=url,
                        metadata={"qr_index": idx, "source": intel_result.source},
                    ))
            except Exception:
                pass

        # QR model classification (Phase 3 candidate) - classify payload for benign/malicious/tampered
        qr_model_result = None
        try:
            qr_model_result = await model_manager.classify_qr(qr_payload)
            qr_model_indicators = [
                ScanIndicator(
                    type=ind.get("type", "qr_model"),
                    description=ind.get("description", "QR model classification"),
                    severity=IndicatorSeverity(ind.get("severity", "medium")) if ind.get("severity") in ("low", "medium", "high", "critical") else IndicatorSeverity.MEDIUM,
                    matched_value=ind.get("matched_value", qr_payload[:200]),
                    metadata={"qr_index": idx, **(ind.get("metadata") or {})},
                )
                for ind in qr_model_result.indicators
            ]
            qr_indicators.extend(qr_model_indicators)
            if qr_model_result.risk_score > qr_url_risk:
                qr_url_risk = qr_model_result.risk_score
            qr_indicators.append(ScanIndicator(
                type="qr_model_classification",
                description=f"QR model classified payload as {qr_model_result.verdict} (confidence {qr_model_result.confidence:.2f})",
                severity=IndicatorSeverity.HIGH if qr_model_result.verdict in ("high_risk", "malicious") else IndicatorSeverity.MEDIUM if qr_model_result.verdict in ("suspicious", "tampered") else IndicatorSeverity.LOW,
                matched_value=qr_payload[:200],
                metadata={"qr_index": idx, "verdict": qr_model_result.verdict, "risk_score": qr_model_result.risk_score, "confidence": qr_model_result.confidence},
            ))
        except Exception as _qr_model_err:
            logger.warning("qr_model_classification_failed", error=str(_qr_model_err))

        # If no URLs and no UPI, classify as text
        text_classification = None
        if not blocked and not urls and not detect_upi_payload(qr_payload):
            text_classification = await model_manager.classify_text(qr_payload, "auto")
            qr_indicators.extend([ScanIndicator(**ind) for ind in text_classification.indicators])
            # Generate explanation for text QR
            qr_explanation = await model_manager.explain_text_async(qr_payload, "auto")
        elif urls:
            # Generate explanation for first URL
            qr_explanation = await model_manager.explain_url_async(qr_urls[0])

        # Add QR-specific indicator for this QR code
        qr_indicators.insert(0, ScanIndicator(
            type="qr_payload",
            description=f"QR #{idx+1} decoded: {qr_payload[:100]}{'...' if len(qr_payload) > 100 else ''}",
            severity=IndicatorSeverity.LOW,
            matched_value=qr_payload[:200],
            metadata={"qr_index": idx},
        ))

        all_indicators.extend(qr_indicators)
        all_qr_indicators.append({
            "qr_index": idx,
            "payload": qr_payload,
            "verdict": None,  # Will be determined after all QR codes processed
            "risk_score": qr_url_risk,
            "qr_model_result": qr_model_result,
            "indicators": qr_indicators,
            "urls": qr_urls,
            "upi_info": qr_upi_info,
            "explanation": qr_explanation,
        })
        all_qr_explanations.append(qr_explanation)

    # Determine overall verdict from all QR codes
    overall_risk_score = 0.0
    overall_verdict = "safe"
    overall_confidence = 0.0
    has_text_classification = False

    for qr_info in all_qr_indicators:
        qr_risk = 0.0
        qr_verdict = "safe"

        # Check if this QR had text classification
        text_inds = [i for i in qr_info["indicators"] if i.type in ["spam", "phishing", "scam", "malicious", "suspicious", "safe"]]
        if text_inds:
            has_text_classification = True
            # Get the max risk from text classification indicators
            for ind in text_inds:
                if ind.severity == IndicatorSeverity.HIGH:
                    qr_risk = max(qr_risk, 0.8)
                elif ind.severity == IndicatorSeverity.MEDIUM:
                    qr_risk = max(qr_risk, 0.5)
                elif ind.severity == IndicatorSeverity.LOW:
                    qr_risk = max(qr_risk, 0.2)

        # Reuse previously calculated URL risk
        qr_risk = max(qr_risk, qr_info["risk_score"])

        # Critical security findings must affect verdict
        for indicator in qr_info["indicators"]:
            if indicator.type in ("unsafe_scheme", "threat_intel"):
                if indicator.severity == IndicatorSeverity.HIGH:
                    qr_risk = max(qr_risk, 0.9)

        # Check UPI high value
        if qr_info["upi_info"] and qr_info["upi_info"].get("amount") and float(qr_info["upi_info"]["amount"]) > 50000:
            qr_risk = max(qr_risk, 0.9)

        model_result = qr_info["qr_model_result"]
        if model_result is None or not model_result.probabilities:
            qr_risk = max(qr_risk, 0.5)

        qr_info["risk_score"] = qr_risk
        qr_info["verdict"] = "high_risk" if qr_risk > 0.7 else "suspicious" if qr_risk > 0.3 else "safe"

        # Overall is the max risk across all QR codes
        overall_risk_score = max(overall_risk_score, qr_risk)

    overall_verdict = "high_risk" if overall_risk_score > 0.7 else "suspicious" if overall_risk_score > 0.3 else "safe"
    primary_qr = max(
        all_qr_indicators,
        key=lambda item: item["risk_score"]
    )

    primary_model = primary_qr["qr_model_result"]

    model_available = bool(
        primary_model is not None
        and primary_model.probabilities
    )

    qr_probabilities = (
        primary_model.probabilities
        if model_available else None
    )

    overall_confidence = (
        primary_model.confidence
        if model_available else 0.0
    )

    # Recommended actions (based on overall verdict and all findings)
    recommended_actions = _get_recommended_actions(overall_verdict, overall_risk_score, all_urls)
    for qr_info in all_qr_indicators:
        if qr_info["upi_info"]:
            recommended_actions.insert(0, f"Verify UPI recipient details in QR #{qr_info['qr_index']+1} before making payment")
            recommended_actions.insert(1, f"Check if you initiated the payment request in QR #{qr_info['qr_index']+1}")

    processing_time_ms = int((time.perf_counter() - start_time) * 1000)

    # Prepare multi-QR response data
    qr_codes_response = []
    for qr_info in all_qr_indicators:
        qr_codes_response.append({
            "index": qr_info["qr_index"],
            "payload": qr_info["payload"],
            "verdict": qr_info["verdict"],
            "risk_score": qr_info["risk_score"],
            "indicators": [ind.model_dump() for ind in qr_info["indicators"]],
            "urls": qr_info["urls"],
            "type": detect_qr_code_type(qr_info["payload"]),
            "explanation": qr_info.get("explanation"),
            "qr_model_confidence": (
                qr_info["qr_model_result"].confidence
                if qr_info["qr_model_result"]
                and qr_info["qr_model_result"].probabilities
                else None
            ),
            "qr_model_probabilities": (
                qr_info["qr_model_result"].probabilities
                if qr_info["qr_model_result"]
                and qr_info["qr_model_result"].probabilities
                else None
            ),
            "qr_model_verdict": (
                qr_info["qr_model_result"].verdict
                if qr_info["qr_model_result"]
                and qr_info["qr_model_result"].probabilities
                else None
            ),
        })

    # Build explanation for QR scan (use first QR code's explanation as primary)
    primary_explanation = primary_qr.get("explanation")
    if primary_explanation:
        # Combine threat intel from all QR codes
        threat_intel_indicators = [ind for ind in all_indicators if ind.type == "threat_intel"]
        explanation_model = Explanation(
            ml_explanation=[MLFeatureContribution(**c) for c in primary_explanation.get("ml_explanation", [])],
            rule_explanation=[ScanIndicator(**ind) for ind in primary_explanation.get("rule_explanation", [])],
            threat_intel_explanation=threat_intel_indicators,
            predicted_class=primary_explanation.get("predicted_class"),
            confidence=primary_explanation.get("confidence", 0.0),
            shap_available=primary_explanation.get("shap_available", False),
        )
    else:
        explanation_model = None

    result = ScanResult(
        scan_id=str(uuid.uuid4()),
        scan_type=ScanType.QR,
        verdict=map_verdict_to_enum(overall_verdict),
        risk_score=overall_risk_score,
        confidence=overall_confidence,
        probabilities=qr_probabilities,
        qr_model_confidence=(
            overall_confidence if model_available else None
        ),
        qr_model_probabilities=qr_probabilities,
        qr_model_verdict=(
            primary_model.verdict if model_available else None
        ),
        primary_qr_index=primary_qr["qr_index"],
        indicators=all_indicators,
        extracted_text=combined_payload,
        extracted_urls=all_urls,
        domain_info=domain_info,
        recommended_actions=recommended_actions,
        timestamp=datetime.now(timezone.utc),
        processing_time_ms=processing_time_ms,
        qr_codes=qr_codes_response if qr_codes_response else None,
        explanation=explanation_model,
    )

    # Save to history
    await save_scan_history(db, ScanType.QR, input_hash, result, user_id=current_user.id)
    await db.commit()

    return result


# ============================================================
# Helpers
# ============================================================

async def _validate_upload_file(file: UploadFile) -> None:
    """Validate uploaded file."""
    # Check content type
    if file.content_type not in settings.ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type. Allowed: {', '.join(settings.ALLOWED_MIME_TYPES)}",
        )

    # Check file size
    content = await file.read(settings.MAX_FILE_SIZE_MB * 1024 * 1024 + 1)
    if len(content) > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Maximum size: {settings.MAX_FILE_SIZE_MB}MB",
        )

    # Verify magic bytes
    if not _is_valid_image(content):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image file",
        )

    # Reset file pointer
    await file.seek(0)


def _is_valid_image(content: bytes) -> bool:
    """Check if bytes represent a valid image by magic bytes."""
    # JPEG
    if content.startswith(b'\xff\xd8\xff'):
        return True
    # PNG
    if content.startswith(b'\x89PNG\r\n\x1a\n'):
        return True
    # WebP
    if content.startswith(b'RIFF') and content[8:12] == b'WEBP':
        return True
    # BMP
    if content.startswith(b'BM'):
        return True
    return False


def _get_recommended_actions(verdict: str, risk_score: float, urls: List[str]) -> List[str]:
    """Generate recommended actions based on verdict."""
    actions = []

    if verdict == "high_risk":
        actions.extend([
            "Do not click any links in this message",
            "Do not provide any personal or financial information",
            "Report to cybercrime.gov.in or call 1930",
            "Block and delete the message",
        ])
        if urls:
            actions.append("Links in this message may be unsafe. Verify the destination independently.")
    elif verdict == "suspicious":
        actions.extend([
            "Exercise caution - this message has suspicious characteristics",
            "Verify independently through official channels",
            "Do not click links without verifying the destination",
            "Report if you believe this is a scam",
        ])
    else:
        actions.extend([
            "This message appears safe based on current analysis",
            "Always verify unexpected requests through official channels",
            "Stay vigilant for future messages",
        ])

    return actions


# Register with main API router
api_router.include_router(router, prefix=f"/{settings.API_VERSION}", tags=["Scan"])
