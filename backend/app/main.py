"""
Cyber Shield AI - FastAPI Application Entry Point.
"""
import sys
from pathlib import Path

from fastapi import FastAPI
import structlog
logger = structlog.get_logger(__name__)
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import settings
from app.database import init_db, close_db
from app.middleware.security import setup_security_middleware
from app.api import router as api_router
from app.core.ml_models import get_model_manager

# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    description="AI-powered multimodal cybersecurity platform for detecting spam, phishing, scams, and cyber threats",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

# Only the existing local web frontend origins may use credentialed APIs.
from app.api.accounts import ALLOWED_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(ALLOWED_ORIGINS),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"],
    allow_headers=["*"],
)

# Setup security middleware
setup_security_middleware(app)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

@app.middleware("http")
async def prevent_private_response_cache(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response

# Include API routes
app.include_router(api_router, prefix="/api")

# Root endpoint
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "name": settings.APP_NAME,
        "version": "1.0.0",
        "docs": "/api/docs",
        "health": "/api/health",
    }

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize database and ML models on startup."""
    await init_db()
    # Load ML models exactly once at startup (safe: missing/corrupt artifacts won't crash app)
    manager = get_model_manager()
    try:
        manager.load_models()
        logger.info("ml_models_loaded_at_startup",
                    text_loaded=manager._text_model is not None,
                    url_loaded=manager._url_model is not None)
    except Exception as e:
        logger.error("ml_models_startup_load_failed", error=str(e))

# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Clean up resources on shutdown."""
    await close_db()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=settings.DEBUG,
    )

# QR scanner rate limiting
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from app.api.scan import limiter

app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler,
)
