"""
Health check API endpoints.
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api import router as api_router
from app.config import settings
from app.database import get_async_session
from app.schemas.common import HealthCheck
from app.core.ml_models import get_model_manager

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthCheck,
    summary="Health check",
    description="Check service health and component status",
)
async def health_check(
    db: AsyncSession = Depends(get_async_session),
) -> HealthCheck:
    """
    Comprehensive health check endpoint.

    Checks:
    - Database connectivity
    - ML model loading status
    - Configuration validity
    """
    checks = {}
    overall_status = "healthy"

    # Check database
    try:
        await db.execute(text("SELECT 1"))
        checks["database"] = "connected"
    except Exception as e:
        checks["database"] = f"error: {str(e)}"
        overall_status = "unhealthy"

    # Check ML models
    model_manager = get_model_manager()
    model_health = model_manager.get_health()
    checks["models"] = model_health
    # CYBERSHIELD_FROZEN_IMAGE_V1
    from app.core.image_fusion_bridge import health as image_fusion_health
    checks["image_fusion"] = image_fusion_health()

    if not model_manager.is_ready:
        overall_status = "degraded" if overall_status == "healthy" else overall_status

    # Check configuration
    try:
        # Validate critical settings
        assert settings.SECRET_KEY and len(settings.SECRET_KEY) >= 32
        assert settings.DATABASE_URL
        checks["configuration"] = "valid"
    except Exception as e:
        checks["configuration"] = f"invalid: {str(e)}"
        overall_status = "unhealthy"

    return HealthCheck(
        status=overall_status,
        version=settings.APP_NAME,
        checks=checks,
    )


@router.get(
    "/health/live",
    summary="Liveness probe",
    description="Kubernetes liveness probe - returns 200 if process is alive",
)
async def liveness_probe() -> dict:
    """Simple liveness probe."""
    return {"status": "alive"}


@router.get(
    "/health/ready",
    summary="Readiness probe",
    description="Kubernetes readiness probe - returns 200 if ready to serve traffic",
)
async def readiness_probe(
    db: AsyncSession = Depends(get_async_session),
) -> dict:
    """
    Readiness probe.

    Checks if service can handle requests (database + models).
    """
    # Quick database check
    try:
        await db.execute(text("SELECT 1"))
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database not ready",
        )

    # Check models
    model_manager = get_model_manager()
    if not model_manager.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded",
        )

    return {"status": "ready"}


# Register with main API router
api_router.include_router(router, prefix=f"/{settings.API_VERSION}", tags=["Health"])