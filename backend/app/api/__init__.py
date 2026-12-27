"""
API routes package.
"""
from fastapi import APIRouter

# Main API router that all route modules register to
router = APIRouter()

# Import all route modules to register them
from app.api import accounts, health, scan, history, stats, safety, vcs

__all__ = ["router", "health", "scan", "history", "stats", "vcs"]
