"""
Common API schemas - Health check, error responses, etc.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthCheck(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Service status: healthy, degraded, unhealthy")
    version: str = Field(..., description="Application version")
    timestamp: datetime = Field(default_factory=lambda: datetime.now())
    checks: Dict[str, Any] = Field(default_factory=dict, description="Component health checks")

    model_config = {
        "json_schema_extra": {
            "example": {
                "status": "healthy",
                "version": "0.1.0",
                "timestamp": "2024-01-15T10:30:00Z",
                "checks": {
                    "database": "connected",
                    "models": "loaded",
                    "redis": "connected",
                },
            }
        }
    }


class ErrorDetail(BaseModel):
    """Individual error detail."""

    field: Optional[str] = Field(None, description="Field name if validation error")
    message: str = Field(..., description="Error message")
    code: str = Field(..., description="Error code")


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Human-readable error message")
    details: List[ErrorDetail] = Field(default_factory=list, description="Detailed errors")
    request_id: Optional[str] = Field(None, description="Request ID for tracing")
    timestamp: datetime = Field(default_factory=lambda: datetime.now())

    model_config = {
        "json_schema_extra": {
            "example": {
                "error": "ValidationError",
                "message": "Invalid input data",
                "details": [
                    {"field": "text", "message": "Text must be at least 1 character", "code": "too_short"}
                ],
                "request_id": "req-123",
                "timestamp": "2024-01-15T10:30:00Z",
            }
        }
    }


class SuccessResponse(BaseModel):
    """Standard success response."""

    success: bool = True
    message: str
    data: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now())


class ValidationErrorResponse(ErrorResponse):
    """Validation error response (422)."""

    error: str = "ValidationError"


class NotFoundErrorResponse(ErrorResponse):
    """Not found error response (404)."""

    error: str = "NotFound"


class RateLimitErrorResponse(ErrorResponse):
    """Rate limit error response (429)."""

    error: str = "RateLimitExceeded"
    retry_after: int = Field(..., description="Seconds until next request allowed")


class InternalErrorResponse(ErrorResponse):
    """Internal server error response (500)."""

    error: str = "InternalServerError"
    message: str = "An unexpected error occurred. Please try again later."


# Pagination

class PaginationParams(BaseModel):
    """Pagination parameters."""

    page: int = Field(default=1, ge=1, description="Page number (1-indexed)")
    page_size: int = Field(default=20, ge=1, le=100, description="Items per page")


class PaginatedResponse(BaseModel):
    """Generic paginated response wrapper."""

    items: List[Any]
    total: int
    page: int
    page_size: int
    total_pages: int

    @classmethod
    def create(cls, items: List[Any], total: int, page: int, page_size: int) -> "PaginatedResponse":
        """Create paginated response."""
        total_pages = (total + page_size - 1) // page_size if total > 0 else 0
        return cls(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
        )