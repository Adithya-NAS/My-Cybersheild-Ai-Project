"""
Configuration management using Pydantic Settings.

All settings can be overridden via environment variables or .env file.
Environment variables take precedence over .env file values.
"""
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with validation."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    APP_NAME: str = "Cyber Shield AI"
    ENVIRONMENT: str = Field(default="development", pattern="^(development|staging|production)$")
    DEBUG: bool = True
    API_VERSION: str = "v1"
    API_PREFIX: str = "/api"

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1

    # Security
    SECRET_KEY: str = Field(
        default="your-super-secret-key-change-in-production-min-32-chars",
        min_length=32,
    )
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///./cybershield.db"

    # CORS
    ALLOWED_ORIGINS: List[str] = Field(
        default=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5500",
            "http://127.0.0.1:5500",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "capacitor://localhost",
            "http://localhost",
        ]
    )
    CORS_ALLOW_CREDENTIALS: bool = True
    CORS_ALLOW_METHODS: List[str] = ["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"]
    CORS_ALLOW_HEADERS: List[str] = ["*"]

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def parse_origins(cls, v):
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",")]
        return v

    # Rate Limiting
    RATE_LIMIT_STORAGE: str = "memory://"
    RATE_LIMIT_DEFAULT: str = "60/minute"
    RATE_LIMIT_SCAN: str = "20/minute"
    RATE_LIMIT_UPLOADS_PER_MINUTE: int = 10
    RATE_LIMIT_API_PER_MINUTE: int = 60
    RATE_LIMIT_SCANS_PER_MINUTE: int = 20

    # Model Paths
    MODEL_DIR: Path = Field(default=Path(__file__).parent.parent.parent / "models")
    TEXT_MODEL_PATH: Path = Field(default=Path(__file__).parent.parent.parent / "models" / "text_classifier.pkl")
    URL_MODEL_PATH: Path = Field(default=Path(__file__).parent.parent.parent / "models" / "url_classifier.pkl")
    # Image CNN (MobileNetV3 candidate, opt-in, disabled by default)
    IMAGE_CNN_ENABLED: bool = Field(default=True, description="Enable image CNN detection evidence (opt-in, disabled by default)")
    IMAGE_CNN_MODEL_PATH: Path = Field(
        default=Path(__file__).parent.parent.parent / "models" / "candidates" / "image_local_20261222_014907" / "image_model_torchscript.pt",
        description="Path to TorchScript CPU image CNN model",
    )
    IMAGE_CNN_MODEL_DIR: Path = Field(
        default=Path(__file__).parent.parent.parent / "models" / "candidates" / "image_local_20261222_014907",
        description="Directory containing image CNN metadata and exports",
    )

    # QR Model (Phase 3 candidate)
    QR_MODEL_ENABLED: bool = Field(default=True, description="Enable QR code classification model")
    QR_MODEL_PATH: Path = Field(
        default=Path(__file__).parent.parent.parent / "models" / "candidates" / "phase3" / "qr" / "qr_model.xgb",
        description="Path to XGBoost QR classification model",
    )
    QR_MODEL_DIR: Path = Field(
        default=Path(__file__).parent.parent.parent / "models" / "candidates" / "phase3" / "qr",
        description="Directory containing QR model artifacts (vectorizer, feature names, label map, threshold)",
    )

    # Threat Intelligence APIs (Optional)
    VIRUSTOTAL_API_KEY: Optional[str] = None
    GOOGLE_SAFE_BROWSING_KEY: Optional[str] = None
    ABUSEIPDB_KEY: Optional[str] = None

    # File Upload
    MAX_FILE_SIZE_MB: int = 10
    ALLOWED_MIME_TYPES: List[str] = Field(
        default=["image/jpeg", "image/png", "image/webp", "image/bmp"]
    )

    # SSRF Protection
    BLOCKED_NETWORKS: List[str] = Field(
        default=[
            "10.0.0.0/8",
            "172.16.0.0/12",
            "192.168.0.0/16",
            "127.0.0.0/8",
            "169.254.0.0/16",
            "::1/128",
            "fe80::/10",
        ]
    )

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"

    # Pagination
    DEFAULT_PAGE_SIZE: int = 20
    MAX_PAGE_SIZE: int = 100

    # OCR
    USE_GPU: bool = False
    MODEL_CACHE_DIR: Path = Field(default=Path(__file__).parent.parent.parent / "models" / "ocr_cache")


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings instance.

    Using lru_cache ensures settings are only parsed once per process.
    """
    return Settings()


# Global settings instance
settings = get_settings()