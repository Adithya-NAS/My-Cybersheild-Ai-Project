"""
Phase 5D.2 — Canonical URL Feature Extraction (candidate-only)
Cyber Shield AI

A single, deterministic, production-grade URL feature extractor used by BOTH
training and candidate inference. This module is candidate-only: it does NOT
modify backend/app/core/ml_models.py or any production inference code.

Design principles (addressing the Phase 5D.2 root-cause issue):
  * Same implementation for training and inference → no train/inference skew.
  * Deterministic normalization: scheme-less URLs get a default scheme for
    parsing only; the original URL length is preserved.
  * HTTPS is an indicator only — never a safety assumption.
  * Scheme syntax is never counted as path depth.
  * No feature relies on raw dataset-specific formatting as a phishing signal.
  * Malformed / empty / non-string input returns a safe zero-vector; never raises.

Feature order (fixed, 20 features). Must match FEATURE_ORDER exactly.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse, unquote

# ---------------------------------------------------------------------------
# Fixed feature order — training and candidate inference must use this list.
# ---------------------------------------------------------------------------

FEATURE_ORDER: List[str] = [
    "url_length",            # int    — length of the original (stripped) URL string
    "hostname_length",       # int    — length of the hostname (ASCII/idna form, port stripped)
    "num_dots",              # int    — number of '.' in the hostname
    "https_indicator",       # float  — 1.0 if original scheme was https, else 0.0 (indicator only)
    "has_explicit_scheme",   # float  — 1.0 if URL originally carried a scheme, 0.0 if one was added
    "ip_host_indicator",     # float  — 1.0 if hostname is an IPv4 dotted-quad address
    "port_indicator",        # float  — 1.0 if a TCP port is specified
    "subdomain_count",       # int    — hostname labels minus 2 (registrable domain = 2 labels), min 0
    "path_depth",            # int    — non-empty path segments (scheme syntax never counted)
    "query_param_count",     # int    — number of non-empty query parameters
    "has_fragment",          # float  — 1.0 if a URL fragment is present
    "special_char_count",    # int    — special chars in hostname + path + query (excludes scheme)
    "digit_count",           # int    — number of digit characters in the original URL
    "digit_ratio",           # float  — digit_count / max(1, url_length)
    "hostname_entropy",      # float  — Shannon entropy of the hostname (log2)
    "path_entropy",          # float  — Shannon entropy of the path (log2)
    "suspicious_keyword_count",  # int    — number of distinct suspicious keywords present
    "has_executable",        # float  — 1.0 if path ends in an executable extension
    "is_shortened",          # float  — 1.0 if hostname contains a known URL shortener
    "tld_category",          # int    — 0=generic, 1=country, 2=suspicious, 3=unknown
]

NUM_FEATURES: int = len(FEATURE_ORDER)  # 20

_IPV4_RE = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")

_EXECUTABLE_EXTENSIONS = (
    ".exe", ".apk", ".bat", ".sh", ".msi", ".dmg", ".jar", ".run",
    ".com", ".scr", ".ps1", ".vbs",
)

_URL_SHORTENER_DOMAINS = (
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "adf.ly", "bc.vc", "tiny.cc", "short.ly", "rebrand.ly",
)

_SUSPICIOUS_TLDS = {
    "xyz", "top", "club", "online", "site", "vip", "loan", "win", "bid",
    "download", "stream", "racing", "review", "faith", "date", "men",
    "work", "tech", "wang", "bid", "party", "gq", "men",
}

_GENERIC_TLDS = {
    "com", "org", "net", "edu", "gov", "mil", "int", "info", "biz",
    "name", "pro", "mobi", "coop", "aero", "asia", "cat", "jobs",
    "tel", "travel", "museum",
}

_SUSPICIOUS_KEYWORDS = [
    "login", "signin", "sign-in", "signup", "sign-up", "register",
    "secure", "security", "account", "accounts", "verify", "verification",
    "validated", "validation", "update", "updating", "confirm", "confirmation",
    "webscr", "paypal", "banking", "bank", "ebay", "amazon", "apple",
    "microsoft", "google", "dropbox", "office365", "onedrive", "icloud",
    "invoice", "payment", "pay", "password", "passwd", "reset", "unlock",
    "suspended", "alert", "warning", "urgent", "act-now", "limited",
]

_SPECIAL_CHARS = set("!@#$%^&*()_+={}[]|\\:;\"'<>,?/~`")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _entropy(s: str) -> float:
    """Shannon entropy of a string (log2). Returns 0.0 for empty input."""
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _is_ipv4(host: str) -> bool:
    """True if host looks like an IPv4 dotted-quad address."""
    if not _IPV4_RE.match(host):
        return False
    parts = host.split(".")
    try:
        return all(0 <= int(p) <= 255 for p in parts)
    except ValueError:
        return False


def _encode_idna(host: str) -> str:
    """Best-effort IDN → ASCII (punycode) encoding. Falls back to original host."""
    try:
        if host and any(ord(c) > 127 for c in host):
            return host.encode("idna").decode("ascii")
    except Exception:
        pass
    return host


def _tld_category(host: str) -> int:
    """Categorize the TLD: 0=generic, 1=country, 2=suspicious, 3=unknown."""
    if not host or "." not in host:
        return 3
    tld = host.rsplit(".", 1)[-1].lower()
    if tld in _SUSPICIOUS_TLDS:
        return 2
    if len(tld) == 2 and tld.isalpha():
        return 1
    if tld in _GENERIC_TLDS:
        return 0
    return 3


def _suspicious_keyword_count(text_lower: str) -> int:
    """Number of distinct suspicious keywords present in the lowercased text."""
    found = 0
    for kw in _SUSPICIOUS_KEYWORDS:
        if kw in text_lower:
            found += 1
    return found


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_url_features(url) -> Dict[str, object]:
    """
    Extract canonical lexical features from a URL.

    Parameters
    ----------
    url : str or any
        Raw URL string. Non-string, empty, or unparseable input yields a
        safe all-zero feature vector (tld_category = 3 = unknown).

    Returns
    -------
    dict
        Mapping of feature name -> value for every name in FEATURE_ORDER.
        Never raises; never returns NaN or infinity.
    """
    # --- Default (safe) feature vector -------------------------------------
    defaults: Dict[str, object] = {f: 0 for f in FEATURE_ORDER}
    defaults["tld_category"] = 3  # unknown

    # --- Input validation --------------------------------------------------
    if not isinstance(url, str):
        return defaults
    url = url.strip()
    if not url:
        return defaults

    url_length = len(url)

    try:
        # Detect explicit scheme (case-insensitive)
        lower_url = url.lower()
        has_explicit_scheme = "://" in url
        https_indicator = 1 if lower_url.startswith("https://") else 0

        # Normalize for parsing: ensure a scheme so urlparse yields a netloc.
        # Scheme-less URLs get "http://" prepended for parsing only; this does
        # NOT alter url_length and does NOT treat https as a safety signal.
        parse_url = url if has_explicit_scheme else "http://" + url

        parsed = urlparse(parse_url)

        # Hostname: urlparse.lowercases and strips port automatically.
        # May be None for deeply malformed input.
        hostname_raw: Optional[str] = parsed.hostname
        if hostname_raw is None:
            hostname_raw = ""

        port_indicator = 1 if parsed.port is not None else 0

        # IDN handling: convert to punycode for canonical hostname features.
        hostname = _encode_idna(hostname_raw)
        hostname_length = len(hostname)
        num_dots = hostname.count(".")

        ip_host_indicator = 1 if _is_ipv4(hostname_raw) else 0

        # Subdomain count: labels minus 2 (registrable domain), min 0.
        if hostname:
            labels = hostname.split(".")
            subdomain_count = max(0, len(labels) - 2)
        else:
            subdomain_count = 0

        # Path: scheme syntax is never part of the path.
        path: str = parsed.path or ""
        path_depth = len([seg for seg in path.split("/") if seg])

        # Query: count non-empty parameters split by '&'.
        query: str = parsed.query or ""
        query_params = [p for p in query.split("&") if p]
        query_param_count = len(query_params)

        # Fragment present?
        has_fragment = 1 if parsed.fragment else 0

        # Special characters over clearly defined components (excludes scheme).
        special_text = hostname + path + query
        special_char_count = sum(1 for c in special_text if c in _SPECIAL_CHARS)

        # Digits over the original URL.
        digit_count = sum(1 for c in url if c.isdigit())
        digit_ratio = digit_count / max(1, url_length)

        # Entropies.
        hostname_entropy = _entropy(hostname)
        path_entropy = _entropy(path)

        # Suspicious keywords over hostname + path + query (lowercased).
        search_text = (hostname + path + query).lower()
        suspicious_keyword_count = _suspicious_keyword_count(search_text)

        # Executable extension on the path.
        path_lower = path.lower()
        has_executable = 1 if any(path_lower.endswith(ext) for ext in _EXECUTABLE_EXTENSIONS) else 0

        # URL shortener.
        is_shortened = 1 if any(d in hostname for d in _URL_SHORTENER_DOMAINS) else 0

        # TLD category.
        tld_category = _tld_category(hostname)

    except Exception:
        # Any unexpected failure → safe defaults, never raise.
        return defaults

    return {
        "url_length": url_length,
        "hostname_length": hostname_length,
        "num_dots": num_dots,
        "https_indicator": float(https_indicator),
        "has_explicit_scheme": float(has_explicit_scheme),
        "ip_host_indicator": float(ip_host_indicator),
        "port_indicator": float(port_indicator),
        "subdomain_count": subdomain_count,
        "path_depth": path_depth,
        "query_param_count": query_param_count,
        "has_fragment": float(has_fragment),
        "special_char_count": special_char_count,
        "digit_count": digit_count,
        "digit_ratio": digit_ratio,
        "hostname_entropy": hostname_entropy,
        "path_entropy": path_entropy,
        "suspicious_keyword_count": suspicious_keyword_count,
        "has_executable": float(has_executable),
        "is_shortened": float(is_shortened),
        "tld_category": tld_category,
    }


def features_to_vector(features: Dict[str, object]) -> List[float]:
    """
    Convert a feature dict to an ordered float vector matching FEATURE_ORDER.
    Booleans → 1.0/0.0. Missing or non-numeric → 0.0. Never raises.
    """
    vector: List[float] = []
    for f in FEATURE_ORDER:
        val = features.get(f, 0)
        if isinstance(val, bool):
            vector.append(1.0 if val else 0.0)
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            fval = 0.0
        if math.isnan(fval) or math.isinf(fval):
            fval = 0.0
        vector.append(fval)
    return vector


def validate_features(features: Dict[str, object]) -> List[str]:
    """
    Validate a feature dict. Returns a list of error strings (empty = valid).
    Checks: all features present, numeric, finite.
    """
    errors: List[str] = []
    for f in FEATURE_ORDER:
        if f not in features:
            errors.append(f"missing feature: {f}")
            continue
        val = features[f]
        if isinstance(val, bool):
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            errors.append(f"non-numeric feature {f}: {val!r}")
            continue
        if math.isnan(fval) or math.isinf(fval):
            errors.append(f"non-finite feature {f}: {fval}")
    return errors


# ---------------------------------------------------------------------------
# Self-test (runs only when executed directly)
# ---------------------------------------------------------------------------

if __name__ == "__main__":  # pragma: no cover - manual smoke test
    samples = [
        "https://www.example.com/login?user=abc#section",
        "example.com",
        "http://192.168.1.1:8080/path/to/file.exe",
        "bit.ly/xyz123",
        "http://login-secure-paypal.com.verify.example.com/",
        "not a url!!",
        "",
        None,
        "https://مثال.إختبار/ путь",
    ]
    for s in samples:
        feats = extract_url_features(s)
        vec = features_to_vector(feats)
        errs = validate_features(feats)
        line = f"{s!r:60} -> len={len(vec)} errors={errs} tld_cat={feats['tld_category']}"
        print(line.encode("ascii", "replace").decode())
