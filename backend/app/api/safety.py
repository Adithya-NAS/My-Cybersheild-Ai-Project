"""
Safety Tools API endpoints — Phase 3 backend support.
"""
import re

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.api import router as api_router
from app.config import settings
from app.services.domain_analyzer import domain_analyzer


class DomainAnalysisRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048)


class RedirectRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048)
    max_redirects: int = Field(default=5, ge=1, le=10)


class PhoneReputationRequest(BaseModel):
    phone: str = Field(..., min_length=1, max_length=32)


router = APIRouter(prefix="/safety", tags=["Safety"])


@router.post("/domain-analysis")
async def domain_analysis(req: DomainAnalysisRequest):
    try:
        data = await domain_analyzer.analyze(req.url, follow_redirects=True)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    indicators = []
    if data.get("is_typosquat"):
        indicators.append("Possible typosquatting of a known brand")
    if data.get("suspicious_tld"):
        indicators.append("Suspicious TLD")
    if data.get("is_shortener"):
        indicators.append("URL shortener")
    if (data.get("subdomain_count") or 0) > 2:
        indicators.append("Excessive subdomains")
    if data.get("has_suspicious_keywords"):
        indicators.append("Suspicious keywords in domain")
    if data.get("age_days") is not None and data["age_days"] < 30:
        indicators.append(f"Very new domain ({data['age_days']} days)")
    if not data.get("ssl_valid", True):
        indicators.append("Invalid/missing SSL")
    risk = "high_risk" if len(indicators) >= 3 else "suspicious" if len(indicators) >= 1 else "safe"
    return {
        "url": req.url,
        "domain": data.get("domain", ""),
        "indicators": indicators,
        "risk": risk,
        "confirmed_phishing": False,
        "data": data,
        "note": "Indicators only; not confirmed phishing.",
    }


@router.post("/redirects")
async def track_redirects(req: RedirectRequest):
    try:
        info = await domain_analyzer._follow_redirects(req.url, req.max_redirects)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    chain = info.get("redirects", [])
    blocked = any(r.get("status") == "blocked" for r in chain)
    return {
        "start_url": req.url,
        "chain": chain,
        "final_url": info.get("final_url"),
        "blocked": blocked,
        "auto_opened": False,
        "note": "SSRF-protected backend proxy. Links never auto-opened.",
    }


@router.post("/phone-reputation")
async def phone_reputation(req: PhoneReputationRequest):
    phone = req.phone.strip().replace(" ", "").replace("-", "")
    if phone.startswith("+91"):
        phone = phone[3:]
    elif phone.startswith("91") and len(phone) == 12:
        phone = phone[2:]
    valid = bool(re.fullmatch(r"[6-9]\d{9}", phone))
    if not valid:
        return {
            "phone": req.phone,
            "valid": False,
            "message": "Invalid or unsupported number format. Use +91XXXXXXXXXX.",
        }
    provider_configured = bool(getattr(settings, "PHONE_REPUTATION_API_KEY", None))
    if not provider_configured:
        return {
            "phone": "+91" + phone,
            "valid": True,
            "provider_configured": False,
            "message": "No reputation provider configured. No verified spam reports available. Cannot label fraudulent without sufficient evidence.",
            "limitation": "Cannot label fraudulent without sufficient evidence.",
        }
    return {
        "phone": "+91" + phone,
        "valid": True,
        "provider_configured": True,
        "message": "Provider configured; query not implemented in this build.",
        "limitation": "Cannot label fraudulent without sufficient evidence.",
    }


api_router.include_router(router, prefix=f"/{settings.API_VERSION}", tags=["Safety"])
