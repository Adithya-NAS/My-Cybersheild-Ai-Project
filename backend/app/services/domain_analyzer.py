"""
Domain Analysis Service - Analyzes domain characteristics, SSL, age, redirects.
"""
import asyncio
import socket
import ssl
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

import httpx
import whois

from app.config import settings


@dataclass
class DomainAnalysisResult:
    """Result of domain analysis."""
    domain: str
    url: str
    age_days: Optional[int] = None
    registrar: Optional[str] = None
    ssl_valid: bool = False
    ssl_issuer: Optional[str] = None
    ssl_expires: Optional[str] = None
    redirects: list = None
    final_url: Optional[str] = None
    ip_address: Optional[str] = None
    hosting_provider: Optional[str] = None
    country: Optional[str] = None
    is_typosquat: bool = False
    is_shortener: bool = False
    suspicious_tld: bool = False
    subdomain_count: int = 0
    has_suspicious_keywords: bool = False
    pagerank: Optional[float] = None


class DomainAnalyzer:
    """
    Analyze domain characteristics for threat detection.

    Checks:
    - Domain age (WHOIS)
    - SSL certificate validity
    - Redirect chain (with SSRF protection)
    - IP resolution and hosting
    - Typosquatting detection
    - URL shortener detection
    - Suspicious TLDs
    """

    # Known URL shorteners
    SHORTENERS = {
        "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
        "buff.ly", "adf.ly", "bc.vc", "shorte.st", "cutt.ly", "rebrand.ly",
        "short.io", "s.id", "rb.gy", "tiny.cc", "clck.ru", "v.gd",
    }

    # Suspicious TLDs often used for phishing
    SUSPICIOUS_TLDS = {
        "tk", "ml", "ga", "cf", "gq", "xyz", "top", "club", "online",
        "site", "website", "space", "tech", "info", "biz", "loan",
        "download", "stream", "racing", "party", "review", "date",
        "faith", "accountant", "win", "bid", "trade", "science",
    }

    # Legitimate brands for typosquatting detection
    LEGITIMATE_BRANDS = {
        "google", "facebook", "amazon", "microsoft", "apple", "paypal",
        "netflix", "instagram", "whatsapp", "twitter", "linkedin",
        "github", "dropbox", "adobe", "salesforce", "oracle", "ibm",
        "hdfc", "icici", "sbi", "axis", "kotak", "yesbank", "pnb",
        "flipkart", "snapdeal", "myntra", "amazon.in", "jiomart",
        "phonepe", "paytm", "googlepay", "bhim", "upi",
    }

    def __init__(self):
        self.client = httpx.AsyncClient(
            timeout=15.0,
            follow_redirects=False,  # We handle redirects manually
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        )

    async def close(self):
        """Close HTTP client."""
        await self.client.aclose()

    async def analyze(
        self,
        url: str,
        follow_redirects: bool = True,
        max_redirects: int = 5,
    ) -> dict:
        """
        Perform comprehensive domain analysis.

        Args:
            url: URL to analyze
            follow_redirects: Whether to follow redirect chain
            max_redirects: Maximum redirects to follow

        Returns:
            Dictionary with analysis results
        """
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        if domain.startswith("www."):
            domain = domain[4:]

        # Run checks in parallel
        results = await asyncio.gather(
            self._get_domain_age(domain),
            self._check_ssl(domain),
            self._resolve_ip(domain),
            self._check_typosquatting(domain),
            self._check_shortener(domain),
            self._check_suspicious_tld(domain),
            self._analyze_subdomains(domain),
            self._check_suspicious_keywords(domain),
            return_exceptions=True,
        )

        age_days, registrar = results[0] if not isinstance(results[0], Exception) else (None, None)
        ssl_info = results[1] if not isinstance(results[1], Exception) else {}
        ip_info = results[2] if not isinstance(results[2], Exception) else {}
        is_typosquat = results[3] if not isinstance(results[3], Exception) else False
        is_shortener = results[4] if not isinstance(results[4], Exception) else False
        suspicious_tld = results[5] if not isinstance(results[5], Exception) else False
        subdomain_count = results[6] if not isinstance(results[6], Exception) else 0
        has_suspicious_keywords = results[7] if not isinstance(results[7], Exception) else False

        # Follow redirects if requested
        redirect_info = {"redirects": [], "final_url": url}
        if follow_redirects:
            redirect_info = await self._follow_redirects(url, max_redirects)

        return {
            "domain": domain,
            "url": url,
            "age_days": age_days,
            "registrar": registrar,
            "ssl_valid": ssl_info.get("valid", False),
            "ssl_issuer": ssl_info.get("issuer"),
            "ssl_expires": ssl_info.get("expires"),
            "redirects": redirect_info["redirects"],
            "final_url": redirect_info["final_url"],
            "ip_address": ip_info.get("ip"),
            "hosting_provider": ip_info.get("provider"),
            "country": ip_info.get("country"),
            "is_typosquat": is_typosquat,
            "is_shortener": is_shortener,
            "suspicious_tld": suspicious_tld,
            "subdomain_count": subdomain_count,
            "has_suspicious_keywords": has_suspicious_keywords,
        }

    async def _get_domain_age(self, domain: str) -> tuple:
        """Get domain registration age via WHOIS."""
        try:
            # Run in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            w = await loop.run_in_executor(None, lambda: whois.whois(domain))

            creation_date = w.creation_date
            if isinstance(creation_date, list):
                creation_date = creation_date[0]

            if creation_date:
                from datetime import datetime, timezone
                age = (datetime.now(timezone.utc) - creation_date.replace(tzinfo=timezone.utc)).days
                return age, w.registrar
        except Exception:
            pass
        return None, None

    async def _check_ssl(self, domain: str) -> dict:
        """Check SSL certificate validity."""
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, self._fetch_ssl_info, domain)
            return result
        except Exception:
            return {"valid": False}

    def _fetch_ssl_info(self, domain: str) -> dict:
        """Fetch SSL certificate info (sync)."""
        try:
            context = ssl.create_default_context()
            with socket.create_connection((domain, 443), timeout=5) as sock:
                with context.wrap_socket(sock, server_hostname=domain) as ssock:
                    cert = ssock.getpeercert()

                    # Check expiration
                    import datetime
                    not_after = datetime.datetime.strptime(
                        cert["notAfter"], "%b %d %H:%M:%S %Y %Z"
                    ).replace(tzinfo=datetime.timezone.utc)
                    is_valid = not_after > datetime.datetime.now(datetime.timezone.utc)

                    # Get issuer
                    issuer = dict(x[0] for x in cert.get("issuer", [])).get("organizationName", "Unknown")

                    return {
                        "valid": is_valid,
                        "issuer": issuer,
                        "expires": not_after.isoformat(),
                    }
        except Exception:
            pass
        return {"valid": False}

    async def _resolve_ip(self, domain: str) -> dict:
        """Resolve domain to IP and get hosting info."""
        try:
            loop = asyncio.get_event_loop()
            ip = await loop.run_in_executor(None, socket.gethostbyname, domain)

            # Get hosting provider via IP API (optional)
            provider = None
            country = None
            try:
                response = await self.client.get(f"http://ip-api.com/json/{ip}?fields=isp,org,country")
                if response.status_code == 200:
                    data = response.json()
                    provider = data.get("org") or data.get("isp")
                    country = data.get("country")
            except Exception:
                pass

            return {"ip": ip, "provider": provider, "country": country}
        except Exception:
            return {}

    async def _check_typosquatting(self, domain: str) -> bool:
        """Check if domain is a typosquat of a legitimate brand."""
        # Remove TLD
        domain_parts = domain.split(".")
        if len(domain_parts) < 2:
            return False

        main_domain = domain_parts[-2]  # Second-level domain

        for brand in self.LEGITIMATE_BRANDS:
            if self._is_typosquat(main_domain, brand):
                return True
        return False

    def _is_typosquat(self, domain: str, brand: str) -> bool:
        """Check if domain is a typosquat of brand."""
        if domain == brand:
            return False  # Exact match is not typosquatting

        # Check edit distance (simple version)
        if len(domain) > len(brand) + 3 or len(domain) < len(brand) - 2:
            return False

        # Common typosquatting patterns
        patterns = [
            # Character substitution
            brand.replace("o", "0"),
            brand.replace("l", "1"),
            brand.replace("e", "3"),
            brand.replace("a", "4"),
            brand.replace("s", "5"),
            # Missing character
            *[brand[:i] + brand[i+1:] for i in range(len(brand))],
            # Extra character
            *[brand[:i] + c + brand[i:] for i in range(len(brand)+1) for c in "0123456789"],
            # Transposition
            *[brand[:i] + brand[i+1] + brand[i] + brand[i+2:] for i in range(len(brand)-1)],
            # Subdomain-style
            f"{brand}-",
            f"{brand}.",
            f"-{brand}",
            f".{brand}",
        ]

        return domain in patterns or brand in domain

    async def _check_shortener(self, domain: str) -> bool:
        """Check if domain is a known URL shortener."""
        return domain in self.SHORTENERS

    async def _check_suspicious_tld(self, domain: str) -> bool:
        """Check if domain uses suspicious TLD."""
        tld = domain.split(".")[-1] if "." in domain else ""
        return tld in self.SUSPICIOUS_TLDS

    async def _analyze_subdomains(self, domain: str) -> int:
        """Count subdomains (excluding www)."""
        parts = domain.split(".")
        if len(parts) <= 2:
            return 0
        # Exclude www
        subdomains = [p for p in parts[:-2] if p != "www"]
        return len(subdomains)

    async def _check_suspicious_keywords(self, domain: str) -> bool:
        """Check for suspicious keywords in domain."""
        suspicious_keywords = {
            "login", "signin", "verify", "account", "secure", "update",
            "confirm", "validate", "auth", "authenticate", "password",
            "credential", "banking", "wallet", "payment", "billing",
            "support", "help", "service", "customer", "client",
            "security", "alert", "warning", "notice", "urgent",
            "verify", "validation", "confirmation", "recovery",
            "reset", "unlock", "access", "portal", "gateway",
        }

        domain_lower = domain.lower()
        return any(kw in domain_lower for kw in suspicious_keywords)

    async def _follow_redirects(
        self,
        url: str,
        max_redirects: int = 5,
    ) -> dict:
        """
        Follow redirect chain with SSRF protection.

        Blocks:
        - Private IP ranges (10.x, 172.16-31.x, 192.168.x)
        - Loopback (127.x)
        - Link-local (169.254.x)
        - Metadata endpoints (169.254.169.254)
        """
        redirects = []
        current_url = url
        visited = set()

        for i in range(max_redirects):
            if current_url in visited:
                break
            visited.add(current_url)

            try:
                parsed = urlparse(current_url)
                host = parsed.netloc.split(":")[0]

                # Resolve and check for SSRF
                try:
                    ip = socket.gethostbyname(host)
                    if self._is_blocked_ip(ip):
                        redirects.append({
                            "step": i + 1,
                            "url": current_url,
                            "status": "blocked",
                            "reason": "SSRF protection: blocked IP range",
                        })
                        break
                except Exception:
                    pass

                # Make HEAD request
                response = await self.client.head(current_url, follow_redirects=False)
                status_code = response.status_code

                redirects.append({
                    "step": i + 1,
                    "url": current_url,
                    "status": status_code,
                })

                # Check for redirect
                if 300 <= status_code < 400:
                    location = response.headers.get("location")
                    if location:
                        # Resolve relative URLs
                        from urllib.parse import urljoin
                        current_url = urljoin(current_url, location)
                        continue

                # No redirect or final destination
                return {"redirects": redirects, "final_url": current_url}

            except Exception as e:
                redirects.append({
                    "step": i + 1,
                    "url": current_url,
                    "status": "error",
                    "reason": str(e),
                })
                break

        return {"redirects": redirects, "final_url": current_url}

    def _is_blocked_ip(self, ip: str) -> bool:
        """Check if IP is in blocked ranges (SSRF protection)."""
        try:
            import ipaddress
            ip_obj = ipaddress.ip_address(ip)

            # Private ranges
            if ip_obj.is_private:
                return True

            # Loopback
            if ip_obj.is_loopback:
                return True

            # Link-local
            if ip_obj.is_link_local:
                return True

            # Metadata service (AWS, GCP, Azure)
            if str(ip_obj) == "169.254.169.254":
                return True

            # Reserved
            if ip_obj.is_reserved:
                return True

            # Multicast
            if ip_obj.is_multicast:
                return True

        except Exception:
            pass
        return False


# Global instance
domain_analyzer = DomainAnalyzer()