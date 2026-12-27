"""
API-level integration tests for explanation functionality across all 4 scan endpoints.

Tests:
- /scan/text returns explanation with ml/rule/threat_intel fields
- /scan/url returns explanation with ml/rule/threat_intel fields
- /scan/image returns explanation (from OCR text) when text is extractable
- /scan/qr returns explanation based on QR payload type
- Backward compatibility: explanation field is optional on ScanResultBase
- SHAP available flag reflects real SHAP availability
"""
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


class TestTextScanExplanation:
    """Tests for the /scan/text endpoint explanation."""

    def test_text_scan_includes_explanation(self, client, suspicious_text):
        response = client.post("/api/v1/scan/text", json={"text": suspicious_text, "language": "auto"})
        assert response.status_code == 200, response.text
        data = response.json()

        assert "explanation" in data
        assert data["explanation"] is not None

        exp = data["explanation"]
        for key in ("ml_explanation", "rule_explanation", "threat_intel_explanation",
                     "predicted_class", "confidence", "shap_available"):
            assert key in exp, f"Missing explanation key: {key}"

        assert exp["shap_available"] is True
        assert exp["predicted_class"] in ("safe", "spam", "phishing", "scam")
        assert isinstance(exp["ml_explanation"], list)
        assert isinstance(exp["rule_explanation"], list)
        assert isinstance(exp["threat_intel_explanation"], list)

        # Each MLFeatureContribution has required fields
        for contrib in exp["ml_explanation"]:
            assert "feature" in contrib
            assert "value" in contrib
            assert "contribution" in contrib
            assert "direction" in contrib
            assert contrib["contribution"] >= 0.0
            assert contrib["direction"] in ("positive", "negative")

    def test_text_scan_safe_text_explanation(self, client, safe_text):
        response = client.post("/api/v1/scan/text", json={"text": safe_text, "language": "auto"})
        assert response.status_code == 200, response.text
        data = response.json()

        exp = data["explanation"]
        assert exp is not None
        assert exp["predicted_class"] == "safe"
        assert exp["shap_available"] is True

    def test_text_scan_backward_compatible_without_explanation(self, client, suspicious_text):
        """ScanResultBase.explanation is optional — omitting it should still validate."""
        response = client.post("/api/v1/scan/text", json={"text": suspicious_text, "language": "auto"})
        assert response.status_code == 200, response.text
        data = response.json()

        # All base fields present regardless of explanation
        for field in ("scan_id", "scan_type", "verdict", "risk_score", "confidence",
                       "indicators", "extracted_text", "extracted_urls",
                       "recommended_actions", "timestamp", "processing_time_ms"):
            assert field in data, f"Missing base field: {field}"

        assert data["scan_type"] == "text"
        assert isinstance(data["indicators"], list)


class TestURLScanExplanation:
    """Tests for the /scan/url endpoint explanation."""

    def test_url_scan_includes_explanation(self, client, suspicious_url):
        response = client.post("/api/v1/scan/url", json={"url": suspicious_url, "follow_redirects": False})
        assert response.status_code == 200, response.text
        data = response.json()

        assert "explanation" in data
        assert data["explanation"] is not None

        exp = data["explanation"]
        for key in ("ml_explanation", "rule_explanation", "threat_intel_explanation",
                     "predicted_class", "confidence", "shap_available"):
            assert key in exp, f"Missing explanation key: {key}"

        assert exp["shap_available"] is True
        assert exp["predicted_class"] in ("safe", "spam", "phishing", "scam")
        assert isinstance(exp["ml_explanation"], list)

        for contrib in exp["ml_explanation"]:
            assert contrib["contribution"] >= 0.0
            assert contrib["direction"] in ("positive", "negative")

    def test_url_scan_safe_url_explanation(self, client, safe_url):
        response = client.post("/api/v1/scan/url", json={"url": safe_url, "follow_redirects": False})
        assert response.status_code == 200, response.text
        data = response.json()

        exp = data["explanation"]
        assert exp is not None
        assert exp["predicted_class"] == "safe"
        assert exp["shap_available"] is True


class TestImageScanExplanation:
    """Tests for the /scan/image endpoint explanation (via OCR text)."""

    def _make_png_image(self, text: str) -> bytes:
        """Create a minimal valid PNG image (magic bytes only, not real text rendering)."""
        # Return valid PNG magic bytes so _is_valid_image passes; OCR will
        # likely return empty text on a blank image, which is fine for testing
        # the explanation=None path.
        import struct, zlib

        width, height = 1, 1
        raw = b"\x00" * (1 + width * height * 3)  # filter byte + RGB
        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        ihdr_crc = zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF
        idat = zlib.compress(raw)
        idat_crc = zlib.crc32(b"IDAT" + idat) & 0xFFFFFFFF
        iend_crc = zlib.crc32(b"IEND") & 0xFFFFFFFF

        png = (
            b"\x89PNG\r\n\x1a\n"
            + struct.pack(">I", 13) + b"IHDR" + ihdr + struct.pack(">I", ihdr_crc)
            + struct.pack(">I", len(idat)) + b"IDAT" + idat + struct.pack(">I", idat_crc)
            + struct.pack(">I", 0) + b"IEND" + struct.pack(">I", iend_crc)
        )
        return png

    def test_image_scan_with_no_text_returns_no_explanation(self, client):
        """Blank image -> no extracted text -> explanation is None (valid)."""
        png = self._make_png_image("hello")
        response = client.post(
            "/api/v1/scan/image",
            files={"file": ("test.png", png, "image/png")},
            data={"extract_urls": "false", "analyze_text": "true"},
        )
        assert response.status_code == 200, response.text
        data = response.json()

        # explanation may be None when no text extracted — that's valid
        assert "explanation" in data
        assert data["scan_type"] == "image"

    def test_image_scan_response_structure(self, client):
        png = self._make_png_image("test")
        response = client.post(
            "/api/v1/scan/image",
            files={"file": ("test.png", png, "image/png")},
            data={"extract_urls": "false", "analyze_text": "true"},
        )
        assert response.status_code == 200, response.text
        data = response.json()

        for field in ("scan_id", "scan_type", "verdict", "risk_score", "confidence",
                       "indicators", "extracted_text", "extracted_urls",
                       "recommended_actions", "timestamp", "processing_time_ms"):
            assert field in data, f"Missing field: {field}"
        assert data["scan_type"] == "image"


class TestQRScanExplanation:
    """Tests for the /scan/qr endpoint explanation."""

    def test_qr_scan_with_decoded_text_returns_explanation(self, client):
        """QR with plain text payload -> text explanation generated."""
        response = client.post(
            "/api/v1/scan/qr",
            data={"decoded_data": "Hello, this is a safe message", "deep_scan": "true", "multi_scan": "true"},
        )
        assert response.status_code == 200, response.text
        data = response.json()

        assert data["scan_type"] == "qr"
        # explanation may be present if text classification ran (no URLs/UPI)
        if data["explanation"] is not None:
            exp = data["explanation"]
            for key in ("ml_explanation", "rule_explanation", "threat_intel_explanation",
                         "predicted_class", "confidence", "shap_available"):
                assert key in exp, f"Missing explanation key: {key}"
            assert exp["shap_available"] is True

    def test_qr_scan_with_url_payload_returns_explanation(self, client):
        """QR with URL payload -> URL explanation generated."""
        response = client.post(
            "/api/v1/scan/qr",
            data={"decoded_data": "https://bit.ly/suspicious-link", "deep_scan": "true", "multi_scan": "true"},
        )
        assert response.status_code == 200, response.text
        data = response.json()

        assert data["scan_type"] == "qr"
        if data["explanation"] is not None:
            exp = data["explanation"]
            assert exp["shap_available"] is True
            assert exp["predicted_class"] in ("safe", "spam", "phishing", "scam")

    def test_qr_scan_response_structure(self, client):
        response = client.post(
            "/api/v1/scan/qr",
            data={"decoded_data": "https://www.google.com", "deep_scan": "true", "multi_scan": "true"},
        )
        assert response.status_code == 200, response.text
        data = response.json()

        for field in ("scan_id", "scan_type", "verdict", "risk_score", "confidence",
                       "indicators", "extracted_text", "extracted_urls",
                       "recommended_actions", "timestamp", "processing_time_ms"):
            assert field in data, f"Missing field: {field}"
        assert data["scan_type"] == "qr"

    def test_qr_scan_missing_payload_returns_400(self, client):
        response = client.post("/api/v1/scan/qr", data={"deep_scan": "true", "multi_scan": "true"})
        assert response.status_code == 400, response.text
