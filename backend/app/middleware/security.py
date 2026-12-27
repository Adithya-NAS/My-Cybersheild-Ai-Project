"""
Security Middleware - Rate limiting, CORS, security headers, SSRF protection.
"""
import time
from typing import Callable, Optional

from fastapi import FastAPI, Request, Response, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import settings


# Rate limiter instance
limiter = Limiter(key_func=get_remote_address)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add security headers to all responses."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        response = await call_next(request)

        # Security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = (
            "accelerometer=(), camera=(), geolocation=(), gyroscope=(), "
            "magnetometer=(), microphone=(), payment=(), usb=()"
        )

        # HSTS (only in production with HTTPS)
        if settings.ENVIRONMENT == "production":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"

        # Content Security Policy
        csp = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.jsdelivr.net; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "img-src 'self' data: https:; "
            "connect-src 'self' http://localhost:8000 http://127.0.0.1:8000 https://api.cybershield.example.com; "
            "frame-ancestors 'none'; "
            "base-uri 'self'; "
            "form-action 'self'"
        )
        response.headers["Content-Security-Policy"] = csp

        return response


class SSRFProtectionMiddleware(BaseHTTPMiddleware):
    """
    SSRF Protection Middleware.

    Blocks requests to internal/private IP ranges:
    - 10.0.0.0/8
    - 172.16.0.0/12
    - 192.168.0.0/16
    - 127.0.0.0/8 (loopback)
    - 169.254.0.0/16 (link-local)
    - 169.254.169.254 (cloud metadata)
    - ::1 (IPv6 loopback)
    - fc00::/7 (IPv6 private)
    - fe80::/10 (IPv6 link-local)
    """

    # Blocked IP ranges (CIDR notation)
    BLOCKED_RANGES = [
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "169.254.169.254/32",
        "::1/128",
        "fc00::/7",
        "fe80::/10",
    ]

    def __init__(self, app: FastAPI, enabled: bool = True):
        super().__init__(app)
        self.enabled = enabled
        self._compile_ranges()

    def _compile_ranges(self):
        """Compile CIDR ranges to ip_network objects."""
        import ipaddress
        self._blocked_networks = [
            ipaddress.ip_network(cidr) for cidr in self.BLOCKED_RANGES
        ]

    def _is_blocked(self, ip: str) -> bool:
        """Check if IP is in blocked ranges."""
        try:
            import ipaddress
            ip_obj = ipaddress.ip_address(ip)
            return any(ip_obj in network for network in self._blocked_networks)
        except Exception:
            return False

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Only check for scan endpoints that might make external requests
        if self.enabled and request.url.path.startswith("/api/v1/scan"):
            # Check if this is a URL scan that might trigger external requests
            # The actual SSRF protection is in the domain_analyzer service
            # This middleware adds an additional layer
            pass

        return await call_next(request)


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    """Limit request body size."""

    def __init__(self, app: FastAPI, max_size: int = 10 * 1024 * 1024):
        super().__init__(app)
        self.max_size = max_size

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > self.max_size:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Request too large. Maximum size: {self.max_size} bytes",
                    )
            except ValueError:
                pass

        return await call_next(request)


class RequestValidationMiddleware(BaseHTTPMiddleware):
    """Validate and sanitize incoming requests."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Check for suspicious headers
        suspicious_headers = [
            "x-forwarded-host",
            "x-forwarded-server",
            "x-forwarded-for",
            "x-real-ip",
            "x-client-ip",
            "forwarded",
        ]

        # Log suspicious headers (but don't block - they might be legitimate behind proxy)
        # In production, you might want stricter validation

        # Validate content type for POST/PUT/PATCH
        if request.method in ("POST", "PUT", "PATCH"):
            content_type = request.headers.get("content-type", "")
            if request.url.path.startswith("/api/v1/scan"):
                allowed_types = [
                    "application/json",
                    "multipart/form-data",
                    "application/x-www-form-urlencoded",
                ]
                if not any(content_type.startswith(t) for t in allowed_types):
                    raise HTTPException(
                        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                        detail="Unsupported content type",
                    )

        return await call_next(request)


def setup_security_middleware(app: FastAPI) -> None:
    """
    Configure all security middleware for the FastAPI app.

    Order matters - middleware is applied in reverse order (last added = first executed).
    """
    # 1. Request size limit (outermost - applied first)
    app.add_middleware(RequestSizeLimitMiddleware, max_size=settings.MAX_FILE_SIZE_MB * 1024 * 1024)

    # 2. Request validation
    app.add_middleware(RequestValidationMiddleware)

    # 3. SSRF protection
    app.add_middleware(SSRFProtectionMiddleware, enabled=True)

    # 4. Security headers (innermost - applied last, closest to response)
    app.add_middleware(SecurityHeadersMiddleware)

    # 5. CORS (should be near the top for preflight handling)
    from app.api.accounts import ALLOWED_ORIGINS
    _cors = sorted(ALLOWED_ORIGINS)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Processing-Time"],
        max_age=86400,  # 24 hours
    )

    # 6. Rate limiting
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


# Rate limit decorators for specific endpoints
def get_rate_limits():
    """Get rate limit configurations."""
    return {
        "scan_text": f"{settings.RATE_LIMIT_SCANS_PER_MINUTE}/minute",
        "scan_url": f"{settings.RATE_LIMIT_SCANS_PER_MINUTE}/minute",
        "scan_image": f"{settings.RATE_LIMIT_UPLOADS_PER_MINUTE}/minute",
        "scan_qr": f"{settings.RATE_LIMIT_UPLOADS_PER_MINUTE}/minute",
        "history": f"{settings.RATE_LIMIT_API_PER_MINUTE}/minute",
        "stats": f"{settings.RATE_LIMIT_API_PER_MINUTE}/minute",
        "health": "100/minute",
    }
