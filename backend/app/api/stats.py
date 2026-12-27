"""
Statistics and analytics API endpoints.
"""
from datetime import datetime, timezone, timedelta
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select, func, case, desc, and_
from sqlalchemy.ext.asyncio import AsyncSession

from app.api import router as api_router
from app.config import settings
from app.database import get_async_session
from app.api.accounts import Identity, require_user
from app.models.scan_history import ScanHistory
from app.schemas.stats import (
    StatsOverview,
    StatsTrend,
    StatsTrendsResponse,
    ScanTypeBreakdown,
    VerdictBreakdown,
    DetailedStats,
)
from app.schemas.common import ErrorResponse

router = APIRouter(prefix="/stats", tags=["Statistics"])


@router.get(
    "/overview",
    response_model=StatsOverview,
    status_code=status.HTTP_200_OK,
    summary="Get statistics overview",
    description="Get high-level statistics for the dashboard",
)
async def get_stats_overview(
    db: AsyncSession = Depends(get_async_session),
    current_user: Identity = Depends(require_user),
) -> StatsOverview:
    """
    Get overall statistics for dashboard overview.

    Returns:
    - Total scans
    - Scans by verdict
    - Scans by type
    - Average risk score
    - Recent activity
    """
    # Total scans
    total_result = await db.execute(select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id))
    total_scans = total_result.scalar() or 0

    # Scans by verdict
    verdict_query = select(
        ScanHistory.verdict,
        func.count(ScanHistory.id).label("count")
    ).where(ScanHistory.user_id == current_user.id).group_by(ScanHistory.verdict)
    verdict_result = await db.execute(verdict_query)
    verdict_counts = {row.verdict: row.count for row in verdict_result.all()}

    safe_count = verdict_counts.get("safe", 0)
    suspicious_count = verdict_counts.get("suspicious", 0)
    high_risk_count = verdict_counts.get("high_risk", 0)

    # Scans by type
    type_query = select(
        ScanHistory.scan_type,
        func.count(ScanHistory.id).label("count")
    ).where(ScanHistory.user_id == current_user.id).group_by(ScanHistory.scan_type)
    type_result = await db.execute(type_query)
    type_counts = {row.scan_type: row.count for row in type_result.all()}

    # Scans today
    today = datetime.now(timezone.utc).date()
    today_query = select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id).where(
        func.date(ScanHistory.created_at) == today
    )
    today_result = await db.execute(today_query)
    today_scans = today_result.scalar() or 0

    # Scans this week
    week_ago = datetime.now(timezone.utc) - timedelta(days=7)
    week_query = select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id).where(
        ScanHistory.created_at >= week_ago
    )
    week_result = await db.execute(week_query)
    this_week_scans = week_result.scalar() or 0

    # Scans this month
    month_ago = datetime.now(timezone.utc) - timedelta(days=30)
    month_query = select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id).where(
        ScanHistory.created_at >= month_ago
    )
    month_result = await db.execute(month_query)
    this_month_scans = month_result.scalar() or 0

    # Average risk score
    avg_risk_query = select(func.avg(ScanHistory.risk_score)).where(ScanHistory.user_id == current_user.id)
    avg_risk_result = await db.execute(avg_risk_query)
    avg_risk_score = avg_risk_result.scalar() or 0.0

    # Recent scans (last 24 hours)
    yesterday = datetime.now(timezone.utc) - timedelta(days=1)
    recent_query = select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id).where(
        ScanHistory.created_at >= yesterday
    )
    recent_result = await db.execute(recent_query)
    scans_last_24h = recent_result.scalar() or 0

    # Calculate percentages
    safe_percentage = round((safe_count / total_scans * 100) if total_scans > 0 else 0, 1)
    suspicious_percentage = round((suspicious_count / total_scans * 100) if total_scans > 0 else 0, 1)
    high_risk_percentage = round((high_risk_count / total_scans * 100) if total_scans > 0 else 0, 1)

    return StatsOverview(
        total_scans=total_scans,
        safe_count=safe_count,
        suspicious_count=suspicious_count,
        high_risk_count=high_risk_count,
        today_scans=today_scans,
        this_week_scans=this_week_scans,
        this_month_scans=this_month_scans,
        average_risk_score=round(avg_risk_score, 3),
        scans_last_24h=scans_last_24h,
        safe_percentage=safe_percentage,
        suspicious_percentage=suspicious_percentage,
        high_risk_percentage=high_risk_percentage,
    )


@router.get(
    "/trends",
    response_model=StatsTrendsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get scan trends",
    description="Get time-series data for charts (last 7/30 days)",
)
async def get_stats_trends(
    days: int = Query(7, ge=1, le=90, description="Number of days to include"),
    interval: str = Query("day", description="Interval: day, hour"),
    db: AsyncSession = Depends(get_async_session),
    current_user: Identity = Depends(require_user),
) -> StatsTrendsResponse:
    """
    Get time-series scan trends for charts.

    Supports:
    - days: 1-90
    - interval: 'day' or 'hour'
    """
    if interval not in ("day", "hour"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Interval must be 'day' or 'hour'",
        )

    start_date = datetime.now(timezone.utc) - timedelta(days=days)

    if interval == "day":
        # Group by date
        date_trunc = func.date(ScanHistory.created_at)
        group_by = date_trunc
        date_format = "%Y-%m-%d"
    else:
        # Group by hour
        date_trunc = (func.strftime('%Y-%m-%d %H:00', ScanHistory.created_at)
                      if db.bind.dialect.name == 'sqlite' else func.date_trunc('hour', ScanHistory.created_at))
        group_by = date_trunc
        date_format = "%Y-%m-%d %H:00"

    # Scans over time
    scans_query = select(
        date_trunc.label("period"),
        func.count(ScanHistory.id).label("scans"),
        func.count(case((ScanHistory.verdict == "high_risk", 1))).label("high_risk"),
        func.count(case((ScanHistory.verdict == "suspicious", 1))).label("suspicious"),
        func.count(case((ScanHistory.verdict == "safe", 1))).label("safe"),
        func.avg(ScanHistory.risk_score).label("avg_risk"),
    ).where(ScanHistory.user_id == current_user.id).where(
        ScanHistory.created_at >= start_date
    ).group_by(group_by).order_by(group_by)

    scans_result = await db.execute(scans_query)
    scans_data = scans_result.all()

    trends = []
    for row in scans_data:
        # row.period can be a string or datetime depending on the query
        if row.period:
            if hasattr(row.period, 'strftime'):
                period_str = row.period.strftime(date_format)
                period_date = row.period.date() if hasattr(row.period, 'date') else row.period
            else:
                period_str = str(row.period)
                period_date = str(row.period)[:10]
        else:
            period_str = ""
            period_date = datetime.now(timezone.utc).date()

        total_scans = (row.scans or 0)
        trends.append(StatsTrend(
            period=period_str,
            date=period_date,
            safe=row.safe or 0,
            suspicious=row.suspicious or 0,
            high_risk=row.high_risk or 0,
            total=total_scans,
        ))

    # Scan types over time
    type_query = select(
        date_trunc.label("period"),
        ScanHistory.scan_type,
        func.count(ScanHistory.id).label("count"),
    ).where(ScanHistory.user_id == current_user.id).where(
        ScanHistory.created_at >= start_date
    ).group_by(group_by, ScanHistory.scan_type).order_by(group_by)

    type_result = await db.execute(type_query)
    type_data = type_result.all()

    # Organize by scan type
    type_trends = {}
    for row in type_data:
        # row.period can be a string or datetime depending on the query
        if row.period:
            if hasattr(row.period, 'strftime'):
                period = row.period.strftime(date_format)
            else:
                period = str(row.period)
        else:
            period = ""
        if period not in type_trends:
            type_trends[period] = {"text": 0, "url": 0, "image": 0, "qr": 0}
        type_trends[period][row.scan_type] = row.count or 0

    # Map interval to period enum
    period_enum = "daily" if interval == "day" else "hourly"

    return StatsTrendsResponse(
        period=period_enum,
        trends=trends,
        scan_type_trends=type_trends,
        interval=interval,
        days=days,
    )


@router.get(
    "/detailed",
    response_model=DetailedStats,
    status_code=status.HTTP_200_OK,
    summary="Get detailed statistics",
    description="Get comprehensive statistics for admin/analytics view",
)
async def get_detailed_stats(
    db: AsyncSession = Depends(get_async_session),
    current_user: Identity = Depends(require_user),
) -> DetailedStats:
    """
    Get detailed statistics breakdown.

    Includes:
    - Verdict distribution
    - Scan type distribution
    - Risk score distribution
    - Processing time stats
    - Top indicators
    """
    # Verdict breakdown
    verdict_query = select(
        ScanHistory.verdict,
        func.count(ScanHistory.id).label("count"),
        func.avg(ScanHistory.risk_score).label("avg_risk"),
        func.avg(ScanHistory.confidence).label("avg_confidence"),
    ).where(ScanHistory.user_id == current_user.id).group_by(ScanHistory.verdict)
    verdict_result = await db.execute(verdict_query)
    verdict_breakdown = [
        {
            "verdict": row.verdict,
            "count": row.count,
            "percentage": 0,  # Will calculate after
            "avg_risk_score": round(float(row.avg_risk or 0), 3),
            "avg_confidence": round(float(row.avg_confidence or 0), 3),
        }
        for row in verdict_result.all()
    ]

    total = sum(v["count"] for v in verdict_breakdown)
    for v in verdict_breakdown:
        v["percentage"] = round((v["count"] / total * 100) if total > 0 else 0, 1)

    # Scan type breakdown
    type_query = select(
        ScanHistory.scan_type,
        func.count(ScanHistory.id).label("count"),
        func.avg(ScanHistory.risk_score).label("avg_risk"),
        func.avg(ScanHistory.processing_time_ms).label("avg_time"),
    ).where(ScanHistory.user_id == current_user.id).group_by(ScanHistory.scan_type)
    type_result = await db.execute(type_query)
    type_breakdown = [
        {
            "scan_type": row.scan_type,
            "count": row.count,
            "percentage": 0,
            "avg_risk_score": round(float(row.avg_risk or 0), 3),
            "avg_processing_time_ms": round(float(row.avg_time or 0), 1),
        }
        for row in type_result.all()
    ]

    total = sum(t["count"] for t in type_breakdown)
    for t in type_breakdown:
        t["percentage"] = round((t["count"] / total * 100) if total > 0 else 0, 1)

    # Risk score distribution (buckets)
    risk_buckets = [
        (0.0, 0.2, "very_low"),
        (0.2, 0.4, "low"),
        (0.4, 0.6, "medium"),
        (0.6, 0.8, "high"),
        (0.8, 1.0, "very_high"),
    ]
    risk_distribution = []
    for low, high, label in risk_buckets:
        bucket_query = select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id).where(
            and_(
                ScanHistory.risk_score >= low,
                ScanHistory.risk_score < high if high < 1.0 else ScanHistory.risk_score <= high
            )
        )
        bucket_result = await db.execute(bucket_query)
        count = bucket_result.scalar() or 0
        risk_distribution.append({
            "range": f"{low:.1f}-{high:.1f}",
            "label": label,
            "count": count,
        })

    # Processing time stats - use SQLite compatible approach
    time_query = select(
        func.avg(ScanHistory.processing_time_ms).label("avg"),
        func.min(ScanHistory.processing_time_ms).label("min"),
        func.max(ScanHistory.processing_time_ms).label("max"),
    ).where(ScanHistory.user_id == current_user.id)
    time_result = await db.execute(time_query)
    time_row = time_result.first()

    # For median and p95, fetch all values and compute in Python (SQLite doesn't support percentile_cont)
    all_times_query = select(ScanHistory.processing_time_ms).where(ScanHistory.user_id == current_user.id).where(
        ScanHistory.processing_time_ms.isnot(None)
    ).order_by(ScanHistory.processing_time_ms)
    all_times_result = await db.execute(all_times_query)
    all_times = [row[0] for row in all_times_result.all()]

    if all_times:
        n = len(all_times)
        median = all_times[n // 2] if n % 2 == 1 else (all_times[n // 2 - 1] + all_times[n // 2]) / 2
        p95_idx = int(n * 0.95)
        p95 = all_times[min(p95_idx, n - 1)]
    else:
        median = 0
        p95 = 0

    processing_times = {
        "avg_ms": round(float(time_row.avg or 0), 1),
        "min_ms": time_row.min or 0,
        "max_ms": time_row.max or 0,
        "median_ms": round(float(median), 1),
        "p95_ms": round(float(p95), 1),
    }

    # Top indicators (from JSON - requires parsing)
    # Simplified: just count scans with indicators
    indicator_query = select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id).where(
        ScanHistory.indicators_json.isnot(None)
    )
    indicator_result = await db.execute(indicator_query)
    scans_with_indicators = indicator_result.scalar() or 0

    # Compute time-based stats for overview
    today = datetime.now(timezone.utc).date()
    today_query = select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id).where(
        func.date(ScanHistory.created_at) == today
    )
    today_result = await db.execute(today_query)
    today_scans = today_result.scalar() or 0

    week_ago = datetime.now(timezone.utc) - timedelta(days=7)
    week_query = select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id).where(
        ScanHistory.created_at >= week_ago
    )
    week_result = await db.execute(week_query)
    this_week_scans = week_result.scalar() or 0

    month_ago = datetime.now(timezone.utc) - timedelta(days=30)
    month_query = select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id).where(
        ScanHistory.created_at >= month_ago
    )
    month_result = await db.execute(month_query)
    this_month_scans = month_result.scalar() or 0

    yesterday = datetime.now(timezone.utc) - timedelta(days=1)
    recent_query = select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id).where(
        ScanHistory.created_at >= yesterday
    )
    recent_result = await db.execute(recent_query)
    scans_last_24h = recent_result.scalar() or 0

    # Create overview stats for the nested overview field
    overview = StatsOverview(
        total_scans=sum(v["count"] for v in verdict_breakdown),
        safe_count=next((v["count"] for v in verdict_breakdown if v["verdict"] == "safe"), 0),
        suspicious_count=next((v["count"] for v in verdict_breakdown if v["verdict"] == "suspicious"), 0),
        high_risk_count=next((v["count"] for v in verdict_breakdown if v["verdict"] == "high_risk"), 0),
        today_scans=today_scans if 'today_scans' in locals() else 0,
        this_week_scans=this_week_scans if 'this_week_scans' in locals() else 0,
        this_month_scans=this_month_scans if 'this_month_scans' in locals() else 0,
        average_risk_score=round(sum(v["avg_risk_score"] * v["count"] for v in verdict_breakdown) / sum(v["count"] for v in verdict_breakdown), 3) if verdict_breakdown else 0.0,
        scans_last_24h=scans_last_24h if 'scans_last_24h' in locals() else 0,
        safe_percentage=next((v["percentage"] for v in verdict_breakdown if v["verdict"] == "safe"), 0.0),
        suspicious_percentage=next((v["percentage"] for v in verdict_breakdown if v["verdict"] == "suspicious"), 0.0),
        high_risk_percentage=next((v["percentage"] for v in verdict_breakdown if v["verdict"] == "high_risk"), 0.0),
    )

    by_type = ScanTypeBreakdown(
        text=next((t["count"] for t in type_breakdown if t["scan_type"] == "text"), 0),
        url=next((t["count"] for t in type_breakdown if t["scan_type"] == "url"), 0),
        image=next((t["count"] for t in type_breakdown if t["scan_type"] == "image"), 0),
        qr=next((t["count"] for t in type_breakdown if t["scan_type"] == "qr"), 0),
    )

    by_verdict = VerdictBreakdown(
        safe=next((v["count"] for v in verdict_breakdown if v["verdict"] == "safe"), 0),
        suspicious=next((v["count"] for v in verdict_breakdown if v["verdict"] == "suspicious"), 0),
        high_risk=next((v["count"] for v in verdict_breakdown if v["verdict"] == "high_risk"), 0),
    )

    return DetailedStats(
        overview=overview,
        by_type=by_type,
        by_verdict=by_verdict,
        top_indicators=[],
        avg_processing_time_ms=processing_times["avg_ms"],
        error_rate=0.0,
    )


@router.get(
    "/summary",
    response_model=dict,
    status_code=status.HTTP_200_OK,
    summary="Get quick summary stats",
    description="Lightweight endpoint for dashboard widgets",
)
async def get_stats_summary(
    db: AsyncSession = Depends(get_async_session),
    current_user: Identity = Depends(require_user),
) -> dict:
    """
    Get quick summary statistics for dashboard widgets.
    """
    # Quick counts
    total = await db.scalar(select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id)) or 0
    high_risk = await db.scalar(
        select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id).where(ScanHistory.verdict == "high_risk")
    ) or 0
    suspicious = await db.scalar(
        select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id).where(ScanHistory.verdict == "suspicious")
    ) or 0

    # Today
    today = datetime.now(timezone.utc).date()
    today_count = await db.scalar(
        select(func.count(ScanHistory.id)).where(ScanHistory.user_id == current_user.id).where(func.date(ScanHistory.created_at) == today)
    ) or 0

    return {
        "total_scans": total,
        "high_risk": high_risk,
        "suspicious": suspicious,
        "safe": total - high_risk - suspicious,
        "scans_today": today_count,
        "high_risk_percentage": round((high_risk / total * 100) if total > 0 else 0, 1),
    }


# Register with main API router
api_router.include_router(router, prefix=f"/{settings.API_VERSION}", tags=["Statistics"])
