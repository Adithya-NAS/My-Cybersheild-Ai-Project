"""
Database models package.
"""
from app.models.scan_history import ScanHistory
from app.models.threat_intel import ThreatIntel

__all__ = ["ScanHistory", "ThreatIntel"]