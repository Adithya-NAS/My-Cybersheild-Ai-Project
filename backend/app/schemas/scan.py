"""
Scan API schemas - Request and response models for all scan types.
"""
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, HttpUrl, field_validator


class ScanType(str, Enum):
    """Supported scan types."""

    TEXT = "text"
    URL = "url"
    IMAGE = "image"
    QR = "qr"


class Verdict(str, Enum):
    """Risk verdict levels."""

    SAFE = "safe"
    SUSPICIOUS = "suspicious"
    HIGH_RISK = "high_risk"


class LanguageHint(str, Enum):
    """Language hints for text processing."""

    AUTO = "auto"
    EN = "en"
    HI = "hi"
    KN = "kn"
    HI_EN = "hi_en"
    KN_EN = "kn_en"


class IndicatorSeverity(str, Enum):
    """Severity of individual indicators."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ContributionDirection(str, Enum):
    """Direction of feature contribution in SHAP explanation."""

    POSITIVE = "positive"
    NEGATIVE = "negative"


class MLFeatureContribution(BaseModel):
    """Single feature contribution from SHAP explanation."""

    feature: str = Field(..., description="Feature name")
    value: float = Field(..., description="Feature value in this sample")
    contribution: float = Field(..., ge=0.0, description="Absolute contribution magnitude")
    direction: ContributionDirection = Field(..., description="Direction of contribution (positive/negative)")
    raw_contribution: float = Field(..., description="Raw SHAP value (can be negative)")


class ScanIndicator(BaseModel):
    """Individual suspicious indicator found during scan."""

    type: str = Field(
        ...,
        description="Indicator category: keyword, url_pattern, domain_age, sender_reputation, ocr_text, qr_payload, etc.",
    )
    description: str = Field(..., description="Human-readable explanation of the indicator")
    severity: IndicatorSeverity = Field(..., description="Severity level")
    matched_value: Optional[str] = Field(
        None,
        description="The actual text/value that triggered this indicator",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional context (e.g., position in text, regex pattern)",
    )


class Explanation(BaseModel):
    """Complete explanation combining ML, rule-based, and threat intelligence."""

    ml_explanation: List[MLFeatureContribution] = Field(
        default_factory=list,
        description="Top SHAP feature contributions from ML model",
    )
    rule_explanation: List[ScanIndicator] = Field(
        default_factory=list,
        description="Rule-based heuristic indicators",
    )
    threat_intel_explanation: List[ScanIndicator] = Field(
        default_factory=list,
        description="Threat intelligence findings (VirusTotal, GSB, AbuseIPDB)",
    )
    predicted_class: Optional[str] = Field(None, description="Predicted class label")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Prediction confidence")
    shap_available: bool = Field(default=False, description="Whether SHAP was available for this explanation")


class DomainInfo(BaseModel):
    """Domain analysis information for URL scans."""

    domain: str = Field(..., description="Root domain (e.g., example.com)")
    full_url: str = Field(..., description="Original URL scanned")
    age_days: Optional[int] = Field(None, description="Domain age in days from WHOIS")
    registrar: Optional[str] = Field(None, description="Domain registrar name")
    ssl_valid: Optional[bool] = Field(None, description="Whether SSL certificate is valid")
    ssl_issuer: Optional[str] = Field(None, description="SSL certificate issuer")
    ssl_expires: Optional[datetime] = Field(None, description="SSL certificate expiry date")
    ip_address: Optional[str] = Field(None, description="Resolved IP address")
    country: Optional[str] = Field(None, description="Hosting country")
    asn: Optional[str] = Field(None, description="Autonomous System Number")
    hosting_provider: Optional[str] = Field(None, description="Hosting provider name")
    is_shortened: bool = Field(False, description="Whether URL uses a shortening service")
    redirect_chain: List[str] = Field(default_factory=list, description="Redirect chain if followed")
    tranco_rank: Optional[int] = Field(None, description="Tranco popularity rank (lower = more popular)")
    threat_categories: List[str] = Field(default_factory=list, description="Threat categories from intel sources")


class QrCodeEntry(BaseModel):
    """Details of a single QR code found during a QR scan (multi-scan)."""

    index: int = Field(..., description="Position of the QR code in the image/payload sequence")
    payload: str = Field(..., description="Decoded QR code payload")
    verdict: str = Field(..., description="Verdict for this QR code: safe / suspicious / high_risk")
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Risk score 0.0-1.0 for this QR code")
    indicators: List[ScanIndicator] = Field(default_factory=list, description="Indicators found for this QR code")
    urls: List[str] = Field(default_factory=list, description="URLs extracted from this QR code")
    type: str = Field(..., description="QR code type detected (e.g., url, upi, text, wifi, contact)")
    explanation: Optional[Explanation] = Field(None, description="XAI explanation for this individual QR code")

    qr_model_confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    qr_model_probabilities: Optional[Dict[str, float]] = None
    qr_model_verdict: Optional[str] = None


class ScanResultBase(BaseModel):
    """Base scan result fields."""

    scan_id: str = Field(..., description="Unique scan identifier (UUID)")
    scan_type: ScanType = Field(..., description="Type of scan performed")
    verdict: Verdict = Field(..., description="Overall risk verdict")
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Risk score 0.0-1.0")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence 0.0-1.0")
    probabilities: Optional[Dict[str, float]] = Field(None, description="Genuine model prediction probabilities per class (0.0-1.0 each, not forced to sum to 100)")
    indicators: List[ScanIndicator] = Field(default_factory=list, description="Suspicious indicators found")
    extracted_text: Optional[str] = Field(None, description="Text extracted from image/QR")
    extracted_urls: List[str] = Field(default_factory=list, description="URLs extracted from input")
    domain_info: Optional[DomainInfo] = Field(None, description="Domain analysis (URL scans)")
    recommended_actions: List[str] = Field(default_factory=list, description="Recommended user actions")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(), description="Scan timestamp")
    processing_time_ms: int = Field(..., ge=0, description="Processing time in milliseconds")
    # Multi-QR support
    qr_codes: Optional[List[QrCodeEntry]] = Field(default=None, description="Details of all QR codes found (multi-scan)")
    # XAI Explanation
    explanation: Optional[Explanation] = Field(None, description="XAI explanation with ML, rule-based, and threat intel contributions")
    # Per-evidence detection scores (separate evidence sources for image scans)
    ocr_text_detected: Optional[bool] = Field(None, description="Whether OCR extracted any text from the image")
    text_ml_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Text ML model risk score (0.0-1.0)")
    text_ml_verdict: Optional[str] = Field(None, description="Text ML model verdict: safe / suspicious / high_risk")
    url_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Highest URL risk score found in image (0.0-1.0)")
    image_cnn_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Image CNN phishing risk score (only when IMAGE_CNN_ENABLED)")
    image_cnn_verdict: Optional[str] = Field(None, description="Image CNN verdict: safe / high_risk")
    image_cnn_probabilities: Optional[Dict[str, float]] = Field(None, description="Image CNN class probabilities {phishing, safe}")
    image_cnn_enabled: Optional[bool] = Field(None, description="Whether the image CNN feature flag was enabled for this scan")

    qr_model_confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    qr_model_probabilities: Optional[Dict[str, float]] = None
    qr_model_verdict: Optional[str] = None

    primary_qr_index: Optional[int] = None

class ScanResult(ScanResultBase):
    """Complete scan result response."""

    model_config = {
        "json_schema_extra": {
            "example": {
                "scan_id": "550e8400-e29b-41d4-a716-446655440000",
                "scan_type": "text",
                "verdict": "high_risk",
                "risk_score": 0.92,
                "confidence": 0.87,
                "indicators": [
                    {
                        "type": "keyword",
                        "description": "Urgent language demanding immediate action",
                        "severity": "high",
                        "matched_value": "immediately verify your account",
                    },
                    {
                        "type": "url_pattern",
                        "description": "Suspicious shortened URL in message",
                        "severity": "high",
                        "matched_value": "bit.ly/xyz123",
                    },
                ],
                "extracted_text": None,
                "extracted_urls": ["https://bit.ly/xyz123"],
                "domain_info": {
                    "domain": "bit.ly",
                    "full_url": "https://bit.ly/xyz123",
                    "is_shortened": True,
                    "redirect_chain": ["https://bit.ly/xyz123", "https://malicious-site.com/login"],
                },
                "recommended_actions": [
                    "Do not click any links in this message",
                    "Report to cybercrime.gov.in",
                    "Block the sender",
                ],
                "timestamp": "2024-01-15T10:30:00Z",
                "processing_time_ms": 245,
            }
        }
    }


# Request Models

class TextScanRequest(BaseModel):
    """Text message scan request."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Raw message text to analyze",
    )
    language: LanguageHint = Field(
        default=LanguageHint.AUTO,
        description="Language hint for better detection",
    )

    @field_validator("text")
    @classmethod
    def sanitize_text(cls, v: str) -> str:
        """Remove null bytes and control characters except newline/tab."""
        return "".join(ch for ch in v if ch in ("\n", "\t") or ord(ch) >= 32)

    model_config = {
        "json_schema_extra": {
            "example": {
                "text": "Congratulations! You've won ₹10,00,000. Click here to claim: bit.ly/claim-now",
                "language": "auto",
            }
        }
    }


class URLScanRequest(BaseModel):
    """URL scan request."""

    url: HttpUrl = Field(..., description="URL to analyze", max_length=2048)
    follow_redirects: bool = Field(
        default=False,
        description="Analyze redirect chain (SSRF protected)",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "url": "https://bit.ly/suspicious-link",
                "follow_redirects": True,
            }
        }
    }


class ImageScanRequest(BaseModel):
    """Image scan request (for multipart form data documentation)."""

    extract_urls: bool = Field(default=True, description="Extract and analyze URLs from image")
    analyze_text: bool = Field(default=True, description="Run text classifier on extracted text")

    model_config = {
        "json_schema_extra": {
            "example": {
                "extract_urls": True,
                "analyze_text": True,
            }
        }
    }


class QRScanRequest(BaseModel):
    """QR code scan request (for JSON payload with decoded data)."""

    decoded_data: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Decoded QR code payload (URL, text, UPI, etc.)",
    )
    source: str = Field(default="upload", description="Source: camera, upload, manual")

    model_config = {
        "json_schema_extra": {
            "example": {
                "decoded_data": "upi://pay?pa=merchant@upi&pn=Merchant&am=1000",
                "source": "camera",
            }
        }
    }


# Batch Scan (for future optimization)

class BatchScanRequest(BaseModel):
    """Batch scan request for multiple items."""

    items: List[TextScanRequest] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="List of items to scan",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "items": [
                    {"text": "Message 1", "language": "auto"},
                    {"text": "Message 2", "language": "hi_en"},
                ]
            }
        }
    }


class BatchScanResult(BaseModel):
    """Batch scan results."""

    results: List[ScanResult]
    total_processed: int
    total_time_ms: int