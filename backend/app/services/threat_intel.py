"""
Threat Intelligence Service - Integrates with VirusTotal, AbuseIPDB, Google Safe Browsing.
"""
import asyncio
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

import httpx

from app.config import settings
from app.database import get_async_session
from app.models.threat_intel import ThreatIntel
# CYBERSHIELD_OFFLINE_INTEL_V1
import sqlite3
from app.services.offline_threat_intel import Store, combine, local_result, url_key, ip_key, key


@dataclass
class ThreatIntelResult:
    """Result from threat intelligence check."""
    indicator_value: str
    indicator_type: str  # url, domain, ip
    is_malicious: bool
    threat_type: Optional[str] = None
    confidence: float = 0.0
    source: str = "unknown"
    metadata: Optional[dict] = None


class ThreatIntelService:
    """
    Threat intelligence service with caching.

    Checks multiple sources:
    - VirusTotal (domain/URL reputation)
    - AbuseIPDB (IP reputation)
    - Google Safe Browsing (URL safety)
    - Local cache (database)
    """

    def __init__(self):
        self.client = httpx.AsyncClient(timeout=10.0)
        self._cache_ttl = 3600
        self._offline_store = Store()
        self._offline_retry_after = 0.0

    async def close(self):
        """Close HTTP client."""
        await self.client.aclose()

    async def check_url(self, url: str) -> ThreatIntelResult:
        normalized = url_key(url)
        if normalized is None:
            return ThreatIntelResult(indicator_value=url, indicator_type="url",
                is_malicious=False, source="none", metadata={"status":"not_verified_invalid_url"})
        domain = urlparse(normalized).hostname
        try:
            import ipaddress
            literal = ipaddress.ip_address(domain)
        except ValueError:
            literal = None
        if ((literal is not None and not ip_key(domain)) or
            domain.lower().rstrip(".") == "localhost" or domain.lower().endswith(".local")):
            return ThreatIntelResult(indicator_value=url, indicator_type="url",
                is_malicious=False, source="none", metadata={"status":"not_verified_local_address"})
        return await combine(self, ThreatIntelResult, "url", url, [
            lambda: self._check_virustotal_url(url),
            lambda: self._check_google_safe_browsing(url),
            lambda: self._check_abuseipdb_domain(domain),
        ])

    async def check_domain(self, domain: str) -> ThreatIntelResult:
        try:
            import ipaddress
            ipaddress.ip_address(domain.strip())
        except (ValueError, AttributeError):
            pass
        else:
            return await self.check_ip(domain)
        if domain.lower().rstrip(".") == "localhost" or domain.lower().endswith(".local"):
            return ThreatIntelResult(indicator_value=domain, indicator_type="domain",
                is_malicious=False, source="none", metadata={"status":"not_verified_local_address"})
        if key("domain", domain) is None:
            return ThreatIntelResult(indicator_value=domain, indicator_type="domain",
                is_malicious=False, source="none", metadata={"status":"not_verified_invalid_domain"})
        domain = domain.strip().rstrip(".").encode("idna").decode("ascii").lower()
        return await combine(self, ThreatIntelResult, "domain", domain, [
            lambda: self._check_virustotal_domain(domain),
            lambda: self._check_abuseipdb_domain(domain),
        ])

    async def check_ip(self, ip: str) -> ThreatIntelResult:
        if not ip_key(ip):
            return ThreatIntelResult(indicator_value=ip, indicator_type="ip",
                is_malicious=False, source="none", metadata={"status":"not_verified_nonpublic_ip"})
        return await combine(self, ThreatIntelResult, "ip", ip, [
            lambda: self._check_abuseipdb_ip(ip_key(ip)),
        ])

    # ============================================================
    # Source-specific checks
    # ============================================================

    async def _check_virustotal_url(self, url: str) -> Optional[ThreatIntelResult]:
        """Check URL with VirusTotal API."""
        if not settings.VIRUSTOTAL_API_KEY:
            return None

        try:
            # VirusTotal v3 API
            headers = {"x-apikey": settings.VIRUSTOTAL_API_KEY}
            response = await self.client.get(
                f"https://www.virustotal.com/api/v3/urls/{self._vt_url_id(url)}",
                headers=headers,
            )
            if response.status_code == 404:
                # URL not in VT; no existing reputation result
                return None  # Unknown URL: never submit it automatically for analysis.
            elif response.status_code == 200:
                data = response.json()
                stats = data.get("data", {}).get("attributes", {}).get("last_analysis_stats", {})
                malicious = stats.get("malicious", 0)
                suspicious = stats.get("suspicious", 0)
                total = sum(stats.values()) or 1

                is_malicious = malicious > 0 or suspicious > 2
                confidence = min((malicious + suspicious * 0.5) / total, 1.0)

                return ThreatIntelResult(
                    indicator_value=url,
                    indicator_type="url",
                    is_malicious=is_malicious,
                    threat_type="malware" if malicious > 0 else "suspicious",
                    confidence=confidence,
                    source="virustotal",
                    metadata={"stats": stats, "total_engines": total},
                )
        except Exception:
            pass
        return None

    async def _vt_submit_url(self, url: str) -> Optional[ThreatIntelResult]:
        """Submit URL to VirusTotal for analysis."""
        if not settings.VIRUSTOTAL_API_KEY:
            return None

        try:
            headers = {"x-apikey": settings.VIRUSTOTAL_API_KEY}
            response = await self.client.post(
                "https://www.virustotal.com/api/v3/urls",
                headers=headers,
                data={"url": url},
            )
            if response.status_code == 200:
                # Submitted successfully, but results not immediately available
                return ThreatIntelResult(
                    indicator_value=url,
                    indicator_type="url",
                    is_malicious=False,
                    confidence=0.0,
                    source="virustotal",
                    metadata={"status": "submitted_for_analysis"},
                )
        except Exception:
            pass
        return None

    async def _check_virustotal_domain(self, domain: str) -> Optional[ThreatIntelResult]:
        """Check domain with VirusTotal API."""
        if not settings.VIRUSTOTAL_API_KEY:
            return None

        try:
            headers = {"x-apikey": settings.VIRUSTOTAL_API_KEY}
            response = await self.client.get(
                f"https://www.virustotal.com/api/v3/domains/{domain}",
                headers=headers,
            )
            if response.status_code == 200:
                data = response.json()
                stats = data.get("data", {}).get("attributes", {}).get("last_analysis_stats", {})
                malicious = stats.get("malicious", 0)
                suspicious = stats.get("suspicious", 0)
                total = sum(stats.values()) or 1

                is_malicious = malicious > 0 or suspicious > 2
                confidence = min((malicious + suspicious * 0.5) / total, 1.0)

                return ThreatIntelResult(
                    indicator_value=domain,
                    indicator_type="domain",
                    is_malicious=is_malicious,
                    threat_type="malware" if malicious > 0 else "suspicious",
                    confidence=confidence,
                    source="virustotal",
                    metadata={"stats": stats, "total_engines": total},
                )
        except Exception:
            pass
        return None

    def _vt_url_id(self, url: str) -> str:
        """Generate VirusTotal URL ID (base64 encoded URL without padding)."""
        import base64
        return base64.urlsafe_b64encode(url.encode()).decode().strip("=")

    async def _check_google_safe_browsing(self, url: str) -> Optional[ThreatIntelResult]:
        """Check URL with Google Safe Browsing API."""
        if not settings.GOOGLE_SAFE_BROWSING_API_KEY:
            return None

        try:
            response = await self.client.post(
                f"https://safebrowsing.googleapis.com/v4/threatMatches:find?key={settings.GOOGLE_SAFE_BROWSING_API_KEY}",
                json={
                    "client": {
                        "clientId": "cybershield-ai",
                        "clientVersion": "1.0",
                    },
                    "threatInfo": {
                        "threatTypes": [
                            "MALWARE",
                            "SOCIAL_ENGINEERING",
                            "UNWANTED_SOFTWARE",
                            "POTENTIALLY_HARMFUL_APPLICATION",
                        ],
                        "platformTypes": ["ANY_PLATFORM"],
                        "threatEntryTypes": ["URL"],
                        "threatEntries": [{"url": url}],
                    },
                },
            )
            if response.status_code == 200:
                data = response.json()
                matches = data.get("matches", [])
                if matches:
                    threat_type = matches[0].get("threatType", "unknown").lower()
                    return ThreatIntelResult(
                        indicator_value=url,
                        indicator_type="url",
                        is_malicious=True,
                        threat_type=threat_type,
                        confidence=0.95,
                        source="google_safe_browsing",
                        metadata={"matches": matches},
                    )
                return ThreatIntelResult(
                    indicator_value=url,
                    indicator_type="url",
                    is_malicious=False,
                    confidence=0.8,
                    source="google_safe_browsing",
                )
        except Exception:
            pass
        return None

    async def _check_abuseipdb_domain(self, domain: str) -> Optional[ThreatIntelResult]:
        if not settings.ABUSEIPDB_API_KEY or not domain:
            return None
        try:
            import socket
            ip = ip_key(domain)
            if not ip:
                if key("domain", domain) is None:
                    return None
                ip = ip_key(await asyncio.wait_for(asyncio.to_thread(socket.gethostbyname, domain), timeout=2))
            if ip:
                return await self._check_abuseipdb_ip(ip, domain=domain)
        except Exception:
            pass
        return None

    async def _check_abuseipdb_ip(self, ip: str, domain: Optional[str] = None) -> Optional[ThreatIntelResult]:
        """Check IP with AbuseIPDB."""
        if not settings.ABUSEIPDB_API_KEY:
            return None

        try:
            headers = {"Key": settings.ABUSEIPDB_API_KEY, "Accept": "application/json"}
            params = {"ipAddress": ip, "maxAgeInDays": 30, "verbose": True}
            response = await self.client.get(
                "https://api.abuseipdb.com/api/v2/check",
                headers=headers,
                params=params,
            )
            if response.status_code == 200:
                data = response.json().get("data", {})
                abuse_score = data.get("abuseConfidenceScore", 0)
                total_reports = data.get("totalReports", 0)

                is_malicious = abuse_score > 25 or total_reports > 5
                confidence = min(abuse_score / 100.0, 1.0)

                return ThreatIntelResult(
                    indicator_value=ip,
                    indicator_type="ip",
                    is_malicious=is_malicious,
                    threat_type="abuse" if is_malicious else "clean",
                    confidence=confidence,
                    source="abuseipdb",
                    metadata={
                        "abuse_score": abuse_score,
                        "total_reports": total_reports,
                        "country": data.get("countryCode"),
                        "isp": data.get("isp"),
                        "domain": domain,
                    },
                )
        except Exception:
            pass
        return None

    # ============================================================
    # Caching
    # ============================================================

    async def _get_cached(self, indicator_type: str, indicator_value: str) -> Optional[ThreatIntelResult]:
        # Legacy rows are ambiguous: benign threat_type values could appear malicious.
        return await local_result(self._offline_store, ThreatIntelResult, indicator_type, indicator_value)

    async def _cache_result(self, result: ThreatIntelResult) -> None:
        try:
            await asyncio.to_thread(self._offline_store.cache_positive, result)
        except (OSError, ValueError, TypeError, sqlite3.Error):
            pass


# Global instance
threat_intel_service = ThreatIntelService()