"""
Statistics API schemas for dashboard.
"""
from datetime import date, datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class StatsOverview(BaseModel):
    """Dashboard overview statistics."""

    total_scans: int = Field(..., ge=0, description="Total scans all time")
    safe_count: int = Field(..., ge=0, description="Safe/low risk scans")
    suspicious_count: int = Field(..., ge=0, description="Suspicious/medium risk scans")
    high_risk_count: int = Field(..., ge=0, description="High risk scans")
    today_scans: int = Field(..., ge=0, description="Scans today")
    this_week_scans: int = Field(..., ge=0, description="Scans this week")
    this_month_scans: int = Field(..., ge=0, description="Scans this month")
    average_risk_score: float = Field(..., ge=0.0, le=1.0)
    scans_last_24h: int = Field(..., ge=0)

    # Percentages (computed)
    safe_percentage: float = Field(default=0.0, ge=0.0, le=100.0)
    suspicious_percentage: float = Field(default=0.0, ge=0.0, le=100.0)
    high_risk_percentage: float = Field(default=0.0, ge=0.0, le=100.0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "total_scans": 125,
                "safe_count": 105,
                "suspicious_count": 12,
                "high_risk_count": 8,
                "today_scans": 15,
                "this_week_scans": 42,
                "this_month_scans": 87,
                "average_risk_score": 0.15,
                "scans_last_24h": 15,
                "safe_percentage": 84.0,
                "suspicious_percentage": 9.6,
                "high_risk_percentage": 6.4,
            }
        }
    }


from enum import StrEnum


class StatsTrendPeriod(StrEnum):
    """Trend period enum."""

    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


class StatsTrend(BaseModel):
    """Single trend data point."""

    period: str = Field(..., description="Period label (date for daily, week for weekly, month for monthly)")
    period_date: date = Field(..., description="Period start date", alias="date")
    safe: int = Field(..., ge=0)
    suspicious: int = Field(..., ge=0)
    high_risk: int = Field(..., ge=0)
    total: int = Field(..., ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "period": "2024-01-15",
                "date": "2024-01-15",
                "safe": 12,
                "suspicious": 2,
                "high_risk": 1,
                "total": 15,
            }
        }
    }


class StatsTrendsResponse(BaseModel):
    """Trends response with metadata."""

    period: StatsTrendPeriod = Field(..., description="Requested period")
    days: int = Field(..., description="Number of days in range")
    trends: List[StatsTrend] = Field(..., description="Trend data points")
    generated_at: datetime = Field(default_factory=lambda: datetime.now())

    model_config = {
        "json_schema_extra": {
            "example": {
                "period": "daily",
                "days": 30,
                "trends": [
                    {"period": "2024-01-01", "date": "2024-01-01", "safe": 10, "suspicious": 1, "high_risk": 0, "total": 11},
                    {"period": "2024-01-02", "date": "2024-01-02", "safe": 8, "suspicious": 2, "high_risk": 1, "total": 11},
                ],
                "generated_at": "2024-01-15T10:30:00Z",
            }
        }
    }


class ScanTypeBreakdown(BaseModel):
    """Scan counts by type."""

    text: int = 0
    url: int = 0
    image: int = 0
    qr: int = 0

    def total(self) -> int:
        return self.text + self.url + self.image + self.qr


class VerdictBreakdown(BaseModel):
    """Scan counts by verdict."""

    safe: int = 0
    suspicious: int = 0
    high_risk: int = 0

    def total(self) -> int:
        return self.safe + self.suspicious + self.high_risk


class DetailedStats(BaseModel):
    """Detailed statistics for admin/analytics."""

    overview: StatsOverview
    by_type: ScanTypeBreakdown
    by_verdict: VerdictBreakdown
    top_indicators: List[dict] = Field(default_factory=list, description="Most common indicators")
    avg_processing_time_ms: float = 0.0
    error_rate: float = 0.0