"""
Threat Intelligence cache model.

Caches results from external threat intelligence APIs (VirusTotal, Google Safe Browsing, etc.)
to reduce API calls and improve response times.
"""
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import DateTime, Float, Index, Integer, String, UniqueConstraint, func, JSON
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class ThreatIntel(Base):
    """
    Cached threat intelligence indicator.

    Stores known malicious indicators (domains, URLs, IPs, file hashes)
    from external sources for fast lookup.
    """

    __tablename__ = "threat_intel"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    # Indicator details
    indicator_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        index=True,
        comment="Type: domain, url, ip, hash, email, phone",
    )

    indicator_value: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
        index=True,
        comment="The actual indicator value",
    )

    # Threat classification
    threat_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        comment="Classification: phishing, malware, spam, scam, botnet, etc.",
    )

    confidence: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        comment="Confidence score 0.0-1.0 from source",
    )

    # Source tracking
    source: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        comment="Source: virustotal, google_safe_browsing, abuseipdb, manual, internal",
    )

    source_id: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="External ID from source (e.g., VirusTotal analysis ID)",
    )

    # Timestamps
    first_seen: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )

    last_seen: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )

    expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
        comment="When this indicator expires (TTL from source)",
    )

    # Additional metadata
    metadata_json: Mapped[Optional[Dict]] = mapped_column(
        JSON,
        default=dict,
        comment="Additional source-specific metadata",
    )

    # Status
    is_active: Mapped[bool] = mapped_column(
        default=True,
        nullable=False,
        index=True,
        comment="Whether this indicator is currently considered active",
    )

    # Constraints
    __table_args__ = (
        UniqueConstraint(
            "indicator_type",
            "indicator_value",
            "source",
            name="uq_threat_intel_type_value_source",
        ),
        Index("ix_threat_intel_type_active", "indicator_type", "is_active"),
        Index("ix_threat_intel_lookup", "indicator_type", "indicator_value", "is_active"),
    )

    def __repr__(self) -> str:
        return f"<ThreatIntel(type={self.indicator_type}, value={self.indicator_value[:50]}, threat={self.threat_type})>"