"""
Scan history API schemas.
"""
from datetime import date, datetime
from typing import List, Optional

from pydantic import BaseModel, Field

from app.schemas.scan import ScanResult, ScanType, Verdict


class ScanHistoryItem(BaseModel):
    """Single scan history item (summary for list view)."""

    scan_id: str
    scan_type: ScanType
    verdict: Verdict
    risk_score: float
    confidence: float
    input_preview: str = Field(..., description="First 100 chars of input")
    created_at: datetime
    processing_time_ms: int

    model_config = {
        "json_schema_extra": {
            "example": {
                "scan_id": "550e8400-e29b-41d4-a716-446655440000",
                "scan_type": "text",
                "verdict": "suspicious",
                "risk_score": 0.65,
                "confidence": 0.78,
                "input_preview": "URGENT: Your account will be closed...",
                "created_at": "2024-01-15T10:30:00Z",
                "processing_time_ms": 180,
            }
        }
    }


class ScanHistoryResponse(BaseModel):
    """Paginated scan history response."""

    items: List[ScanHistoryItem]
    total: int = Field(..., ge=0, description="Total items matching filters")
    page: int = Field(..., ge=1, description="Current page number")
    page_size: int = Field(..., ge=1, le=100, description="Items per page")
    total_pages: int = Field(..., ge=0, description="Total number of pages")

    model_config = {
        "json_schema_extra": {
            "example": {
                "items": [
                    {
                        "scan_id": "550e8400-e29b-41d4-a716-446655440000",
                        "scan_type": "text",
                        "verdict": "suspicious",
                        "risk_score": 0.65,
                        "confidence": 0.78,
                        "input_preview": "URGENT: Your account will be closed...",
                        "created_at": "2024-01-15T10:30:00Z",
                        "processing_time_ms": 180,
                    }
                ],
                "total": 45,
                "page": 1,
                "page_size": 20,
                "total_pages": 3,
            }
        }
    }


class ScanHistoryFilters(BaseModel):
    """Filters for scan history queries."""

    page: int = Field(default=1, ge=1, description="Page number")
    page_size: int = Field(default=20, ge=1, le=100, description="Items per page")
    scan_type: Optional[ScanType] = Field(None, description="Filter by scan type")
    verdict: Optional[Verdict] = Field(None, description="Filter by verdict")
    date_from: Optional[date] = Field(None, description="Filter from date (inclusive)")
    date_to: Optional[date] = Field(None, description="Filter to date (inclusive)")
    search: Optional[str] = Field(None, description="Search in input text", max_length=200)

    model_config = {
        "json_schema_extra": {
            "example": {
                "page": 1,
                "page_size": 20,
                "scan_type": "text",
                "verdict": "high_risk",
                "date_from": "2024-01-01",
                "date_to": "2024-01-31",
                "search": "OTP",
            }
        }
    }


class ScanDetailResponse(ScanResult):
    """Full scan detail response (extends ScanResult with history metadata)."""

    history_details_saved: bool = False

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
                    }
                ],
                "extracted_text": None,
                "extracted_urls": ["https://bit.ly/xyz123"],
                "domain_info": {
                    "domain": "bit.ly",
                    "full_url": "https://bit.ly/xyz123",
                    "is_shortened": True,
                },
                "recommended_actions": [
                    "Do not click any links in this message",
                    "Report to cybercrime.gov.in",
                ],
                "timestamp": "2024-01-15T10:30:00Z",
                "processing_time_ms": 245,
            }
        }
    }
