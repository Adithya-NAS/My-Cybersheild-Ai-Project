"""
Scan history API endpoints.
"""
from datetime import datetime, timezone
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select, func, desc, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.api import router as api_router
from app.config import settings
from app.database import get_async_session
from app.api.accounts import Identity, require_user
from app.models.scan_history import ScanHistory, User
from app.utils.history_snapshot import unpack_history_metadata, input_preview
from pydantic import ValidationError
from app.schemas.history import (
    ScanHistoryItem,
    ScanHistoryResponse,
    ScanHistoryFilters,
    ScanDetailResponse,
)
from app.schemas.common import PaginationParams, ErrorResponse

router = APIRouter(prefix="/history", tags=["History"])


@router.get(
    "",
    response_model=ScanHistoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Get scan history",
    description="Retrieve paginated scan history with optional filters",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid parameters"},
        422: {"model": ErrorResponse, "description": "Validation error"},
    },
)
async def get_scan_history(
    scan_type: Optional[str] = Query(None, description="Filter by scan type"),
    verdict: Optional[str] = Query(None, description="Filter by verdict"),
    start_date: Optional[datetime] = Query(None, description="Filter from date"),
    end_date: Optional[datetime] = Query(None, description="Filter to date"),
    min_risk_score: Optional[float] = Query(None, ge=0.0, le=1.0, description="Minimum risk score"),
    max_risk_score: Optional[float] = Query(None, ge=0.0, le=1.0, description="Maximum risk score"),
    search: Optional[str] = Query(None, description="Search in extracted text/URLs"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    sort_by: str = Query("created_at", description="Sort field"),
    sort_order: str = Query("desc", description="Sort order (asc/desc)"),
    db: AsyncSession = Depends(get_async_session),
    current_user: Identity = Depends(require_user),
) -> ScanHistoryResponse:
    """
    Get paginated scan history with filters.

    Supports filtering by:
    - scan_type: text, url, image, qr
    - verdict: safe, suspicious, high_risk
    - date range
    - risk score range
    - text search in extracted content
    """
    # Build query
    query = select(ScanHistory).where(ScanHistory.user_id == current_user.id)

    # Apply filters
    if scan_type:
        query = query.where(ScanHistory.scan_type == scan_type)
    if verdict:
        query = query.where(ScanHistory.verdict == verdict)
    if start_date:
        query = query.where(ScanHistory.created_at >= start_date)
    if end_date:
        query = query.where(ScanHistory.created_at <= end_date)
    if min_risk_score is not None:
        query = query.where(ScanHistory.risk_score >= min_risk_score)
    if max_risk_score is not None:
        query = query.where(ScanHistory.risk_score <= max_risk_score)
    if search:
        search_term = f"%{search}%"
        query = query.where(
            ScanHistory.extracted_text.ilike(search_term) |
            ScanHistory.extracted_urls_json.ilike(search_term) |
            ScanHistory.indicators_json.ilike(search_term)
        )

    # Count total
    count_query = select(func.count()).select_from(query.subquery())
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    # Apply sorting
    # Whitelist columns; tie-break by record ID for stable report pagination.
    columns = {"created_at": ScanHistory.created_at, "risk_score": ScanHistory.risk_score,
               "scan_type": ScanHistory.scan_type, "verdict": ScanHistory.verdict,
               "confidence": ScanHistory.confidence, "processing_time_ms": ScanHistory.processing_time_ms,
               "id": ScanHistory.id}
    sort_column = columns.get(sort_by, ScanHistory.created_at)
    if sort_order.lower() == "desc":
        query = query.order_by(desc(sort_column), desc(ScanHistory.id))
    else:
        query = query.order_by(sort_column, ScanHistory.id)

    # Apply pagination
    offset = (page - 1) * page_size
    query = query.offset(offset).limit(page_size)

    # Execute
    result = await db.execute(query)
    scans = result.scalars().all()

    # Convert to response items
    items = [
        ScanHistoryItem(
            scan_id=str(scan.id),
            scan_type=scan.scan_type,
            verdict=scan.verdict,
            risk_score=scan.risk_score,
            confidence=scan.confidence,
            input_preview=input_preview(scan),
            processing_time_ms=scan.processing_time_ms,
            created_at=scan.created_at if scan.created_at.tzinfo else scan.created_at.replace(tzinfo=timezone.utc),
        )
        for scan in scans
    ]

    total_pages = (total + page_size - 1) // page_size

    return ScanHistoryResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get(
    "/{scan_id}",
    response_model=ScanDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Get scan details",
    description="Retrieve full details of a specific scan",
    responses={
        404: {"model": ErrorResponse, "description": "Scan not found"},
    },
)
async def get_scan_detail(
    scan_id: UUID,
    db: AsyncSession = Depends(get_async_session),
    current_user: Identity = Depends(require_user),
) -> ScanDetailResponse:
    """
    Get detailed scan result by ID.

    Returns complete scan data including all indicators, extracted content, and metadata.
    """
    query = select(ScanHistory).where(ScanHistory.id == scan_id, ScanHistory.user_id == current_user.id)
    result = await db.execute(query)
    scan = result.scalar_one_or_none()

    if not scan:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scan with ID {scan_id} not found",
        )

    # Convert indicators
    indicators = []
    if scan.indicators_json:
        for ind in scan.indicators_json:
            from app.schemas.scan import ScanIndicator, IndicatorSeverity
            indicators.append(ScanIndicator(
                type=ind.get("type", "unknown"),
                description=ind.get("description", ""),
                severity=IndicatorSeverity(ind.get("severity", "low")),
                matched_value=ind.get("matched_value"),
                metadata=ind.get("metadata"),
            ))

    # Decode reserved metadata without changing the existing database schema.
    domain_data, snapshot, saved = unpack_history_metadata(scan.domain_info_json)
    domain_info = None
    if domain_data:
        from app.schemas.scan import DomainInfo
        domain_info = DomainInfo(**domain_data)

    fields = dict(
        scan_id=str(scan.id),
        scan_type=scan.scan_type,
        verdict=scan.verdict,
        risk_score=scan.risk_score,
        confidence=scan.confidence,
        indicators=indicators,
        extracted_text=scan.extracted_text,
        extracted_urls=scan.extracted_urls_json or [],
        domain_info=domain_info,
        recommended_actions=scan.recommended_actions_json or [],
        timestamp=scan.created_at if scan.created_at.tzinfo else scan.created_at.replace(tzinfo=timezone.utc),
        processing_time_ms=scan.processing_time_ms,
    )
    try:
        return ScanDetailResponse(**fields, **snapshot, history_details_saved=saved)
    except ValidationError:
        # Legacy or damaged optional metadata must not imply a fabricated prediction.
        return ScanDetailResponse(**fields, history_details_saved=False)


@router.delete(
    "/{scan_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete scan from history",
    description="Remove a scan record from history",
    responses={
        404: {"model": ErrorResponse, "description": "Scan not found"},
    },
)
async def delete_scan(
    scan_id: UUID,
    db: AsyncSession = Depends(get_async_session),
    current_user: Identity = Depends(require_user),
) -> None:
    """
    Delete a scan from history.
    """
    query = select(ScanHistory).where(ScanHistory.id == scan_id, ScanHistory.user_id == current_user.id)
    result = await db.execute(query)
    scan = result.scalar_one_or_none()

    if not scan:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scan with ID {scan_id} not found",
        )

    await db.delete(scan)
    await db.commit()


@router.delete(
    "",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Clear scan history",
    description="Remove all scan records from history (use with caution)",
)
async def clear_history(
    db: AsyncSession = Depends(get_async_session),
    current_user: Identity = Depends(require_user),
) -> None:
    """
    Clear all scan history.
    """
    await db.execute(delete(ScanHistory).where(ScanHistory.user_id == current_user.id))
    await db.commit()


# Register with main API router
api_router.include_router(router, prefix=f"/{settings.API_VERSION}", tags=["History"])
