"""
Utility helpers for text processing, URL extraction, UPI parsing, etc.
"""
import re
from typing import List, Optional, Dict, Any
from urllib.parse import urlparse, parse_qs


def extract_urls(text: str) -> List[str]:
    """
    Extract URLs from text.

    Handles:
    - Full URLs (http/https)
    - URLs without protocol (www.example.com)
    - Shortened URLs
    - URLs with query parameters
    """
    if not text:
        return []

    # Regex pattern for URLs
    # Matches http/https URLs, www. domains, and common TLDs
    url_pattern = r'''(?i)
        (?:
            (?:https?://)                    # http:// or https://
            |
            (?:www\.)                        # www.
        )
        [^\s<>"{}|\\^`\[\]]+                 # URL characters
    '''

    urls = re.findall(url_pattern, text, re.VERBOSE)

    # Clean up URLs
    cleaned = []
    for url in urls:
        url = url.strip().rstrip('.,;:!?)\'"')
        # Ensure it has a valid TLD-like ending
        if re.search(r'\.[a-z]{2,}(?:/|$)', url, re.IGNORECASE):
            cleaned.append(url)

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for url in cleaned:
        if url not in seen:
            seen.add(url)
            unique.append(url)

    return unique


def extract_phones(text: str) -> List[str]:
    """Extract phone numbers from text (Indian format)."""
    if not text:
        return []

    # Indian phone patterns
    patterns = [
        r'\+91[\s-]?\d{10}',           # +91 9876543210
        r'91[\s-]?\d{10}',              # 91 9876543210
        r'\b\d{10}\b',                  # 9876543210
        r'\b\d{5}[\s-]?\d{5}\b',        # 98765 43210
    ]

    phones = []
    for pattern in patterns:
        matches = re.findall(pattern, text)
        phones.extend(matches)

    # Normalize
    normalized = []
    for phone in phones:
        # Remove non-digits
        digits = re.sub(r'\D', '', phone)
        if len(digits) == 10 and digits[0] in '6789':
            normalized.append(f"+91{digits}")
        elif len(digits) == 12 and digits.startswith('91'):
            normalized.append(f"+{digits}")

    return list(dict.fromkeys(normalized))


def extract_emails(text: str) -> List[str]:
    """Extract email addresses from text."""
    if not text:
        return []

    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    emails = re.findall(email_pattern, text)

    return list(dict.fromkeys(emails))


def detect_upi_payload(text: str) -> bool:
    """Check if text contains UPI payment payload."""
    if not text:
        return False

    upi_patterns = [
        r'^upi://',
        r'upi://pay\?',
        r'pa=',  # payee address
        r'pn=',  # payee name
        r'am=',  # amount
        r'cu=',  # currency
        r'tn=',  # transaction note
    ]

    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in upi_patterns)


def parse_upi_payload(text: str) -> Dict[str, Any]:
    """Parse UPI payment payload and extract details."""
    result = {}

    if not text:
        return result

    # Handle upi:// URLs
    if text.startswith('upi://'):
        parsed = urlparse(text)
        params = parse_qs(parsed.query)
        for key, value in params.items():
            result[key] = value[0] if value else ''
    else:
        # Try to parse as query string
        if '?' in text:
            _, query = text.split('?', 1)
        else:
            query = text

        params = parse_qs(query)
        for key, value in params.items():
            result[key] = value[0] if value else ''

    # Standard UPI parameter names
    field_mapping = {
        'pa': 'payee_address',
        'pn': 'payee_name',
        'am': 'amount',
        'cu': 'currency',
        'tn': 'transaction_note',
        'tr': 'transaction_ref',
        'mc': 'merchant_code',
        'tid': 'terminal_id',
        'url': 'callback_url',
    }

    # Map to readable names
    mapped = {}
    for key, value in result.items():
        mapped[field_mapping.get(key, key)] = value

    return mapped


def sanitize_text(text: str, max_length: int = 10000) -> str:
    """Sanitize text input for safe processing."""
    if not text:
        return ""

    # Remove null bytes
    text = text.replace('\x00', '')

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)

    # Truncate
    if len(text) > max_length:
        text = text[:max_length] + "..."

    return text.strip()


def compute_risk_level(risk_score: float) -> str:
    """Convert risk score to risk level."""
    if risk_score >= 0.8:
        return "critical"
    elif risk_score >= 0.6:
        return "high"
    elif risk_score >= 0.4:
        return "medium"
    elif risk_score >= 0.2:
        return "low"
    else:
        return "minimal"


def mask_sensitive_data(text: str) -> str:
    """Mask sensitive data in text (cards, OTPs, passwords)."""
    if not text:
        return text

    # Mask credit card numbers
    text = re.sub(r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b', '**** **** **** ****', text)

    # Mask OTPs (4-6 digits)
    text = re.sub(r'\b\d{4,6}\b', '****', text)

    # Mask potential passwords
    text = re.sub(r'(?i)(password|passwd|pwd)[\s:=]+[\S]+', r'\1: ********', text)

    # Mask UPI PINs
    text = re.sub(r'(?i)(upi\s*pin|mpin)[\s:=]+[\d]+', r'\1: ****', text)

    return text


def get_file_extension(filename: str) -> str:
    """Get file extension from filename."""
    if not filename:
        return ""
    return filename.split('.')[-1].lower() if '.' in filename else ""


def is_valid_image_extension(filename: str) -> bool:
    """Check if file has valid image extension."""
    valid_extensions = {'jpg', 'jpeg', 'png', 'webp', 'bmp', 'gif', 'tiff'}
    ext = get_file_extension(filename)
    return ext in valid_extensions


def format_file_size(size_bytes: int) -> str:
    """Format file size in human readable format."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def generate_scan_id() -> str:
    """Generate unique scan ID."""
    import uuid
    return str(uuid.uuid4())


def parse_accept_language(header: str) -> List[str]:
    """Parse Accept-Language header into ordered language list."""
    if not header:
        return ['en']

    languages = []
    for part in header.split(','):
        lang = part.split(';')[0].strip().lower()
        if lang:
            languages.append(lang)

    return languages or ['en']


def get_client_ip(request) -> str:
    """Extract client IP from request (handles proxies)."""
    # Check X-Forwarded-For header
    forwarded = request.headers.get('X-Forwarded-For')
    if forwarded:
        return forwarded.split(',')[0].strip()

    # Check X-Real-IP header
    real_ip = request.headers.get('X-Real-IP')
    if real_ip:
        return real_ip

    # Fallback to client host
    if request.client:
        return request.client.host

    return "unknown"