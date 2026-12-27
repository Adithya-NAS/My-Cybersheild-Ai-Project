"""
Scan History database model.

Stores all scan results for history, statistics, and analytics.
"""
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint, func, JSON
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class ScanHistory(Base):
    """
    Scan history record.

    Each scan (text, url, image, qr) creates one record.
    Used for dashboard statistics and user history.
    """

    __tablename__ = "scan_history"

    # Primary key
    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    # User association (nullable for anonymous scans)
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    # Scan metadata
    scan_type: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        index=True,
        comment="Type of scan: text, url, image, qr",
    )

    input_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
        comment="SHA256 hash of input for deduplication",
    )

    # Results
    verdict: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        index=True,
        comment="Classification: safe, suspicious, high_risk",
    )

    risk_score: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        comment="Risk score 0.0-1.0",
    )

    confidence: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        comment="Model confidence 0.0-1.0",
    )

    # Detailed results (JSON for flexibility)
    indicators_json: Mapped[Optional[List]] = mapped_column(
        JSON,
        default=list,
        comment="List of suspicious indicators found",
    )

    extracted_text: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Text extracted from image/QR (OCR)",
    )

    extracted_urls_json: Mapped[Optional[List]] = mapped_column(
        JSON,
        default=list,
        comment="URLs extracted from input",
    )

    domain_info_json: Mapped[Optional[Dict]] = mapped_column(
        JSON,
        default=None,
        comment="Domain analysis results for URL scans",
    )

    recommended_actions_json: Mapped[Optional[List]] = mapped_column(
        JSON,
        default=list,
        comment="Recommended user actions",
    )

    # Performance
    processing_time_ms: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        comment="Total processing time in milliseconds",
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )

    # Relationships
    user: Mapped[Optional["User"]] = relationship(back_populates="scans")

    # Table constraints and indexes
    __table_args__ = (
        Index("ix_scan_history_user_created", "user_id", "created_at"),
        Index("ix_scan_history_type_verdict", "scan_type", "verdict"),
    )

    def __repr__(self) -> str:
        return f"<ScanHistory(id={self.id}, type={self.scan_type}, verdict={self.verdict})>"


class User(Base):
    """
    User model (for future authentication).

    Currently supports anonymous usage; user_id is optional in ScanHistory.
    """

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    email_hash: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        index=True,
        nullable=False,
        comment="SHA256 hash of email for privacy",
    )

    preferences_json: Mapped[Optional[Dict]] = mapped_column(
        JSON,
        default=dict,
        comment="User preferences (language, notifications, etc.)",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    # Relationships
    scans: Mapped[List["ScanHistory"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<User(id={self.id}, email_hash={self.email_hash[:8]}...)>"