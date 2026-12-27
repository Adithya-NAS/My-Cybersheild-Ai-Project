"""
Pydantic schemas package - API request/response models.
"""
from app.schemas.scan import (
    TextScanRequest,
    URLScanRequest,
    ImageScanRequest,
    QRScanRequest,
    ScanResult,
    ScanIndicator,
    DomainInfo,
)
from app.schemas.stats import (
    StatsOverview,
    StatsTrend,
    StatsTrendPeriod,
)
from app.schemas.history import (
    ScanHistoryItem,
    ScanHistoryResponse,
    ScanHistoryFilters,
)
from app.schemas.common import (
    HealthCheck,
    ErrorResponse,
    SuccessResponse,
)

__all__ = [
    # Scan
    "TextScanRequest",
    "URLScanRequest",
    "ImageScanRequest",
    "QRScanRequest",
    "ScanResult",
    "ScanIndicator",
    "DomainInfo",
    # Stats
    "StatsOverview",
    "StatsTrend",
    "StatsTrendPeriod",
    # History
    "ScanHistoryItem",
    "ScanHistoryResponse",
    "ScanHistoryFilters",
    # Common
    "HealthCheck",
    "ErrorResponse",
    "SuccessResponse",
]