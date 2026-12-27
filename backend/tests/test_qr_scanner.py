"""QR scanner security regression and API integration tests."""

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image
from app.api import scan

ENDPOINT = "/api/v1/scan/qr"


@pytest.fixture
def qr_mocks(monkeypatch):
    scan.limiter.reset()
    manager = SimpleNamespace(
        classify_qr=AsyncMock(
            return_value=SimpleNamespace(
                verdict="safe",
                risk_score=0.1,
                confidence=0.98,
                probabilities={
                    "benign": 0.98,
                    "malicious": 0.01,
                    "tampered": 0.01,
                },
                indicators=[],
            )
        ),
        classify_url=AsyncMock(
            return_value=SimpleNamespace(
                indicators=[], risk_score=0.1
            )
        ),
        classify_text=AsyncMock(
            return_value=SimpleNamespace(
                indicators=[], risk_score=0.1
            )
        ),
        explain_url_async=AsyncMock(return_value=None),
        explain_text_async=AsyncMock(return_value=None),
    )

    monkeypatch.setattr(
        scan, "get_model_manager", lambda: manager
    )

    monkeypatch.setattr(
        scan.domain_analyzer,
        "analyze",
        AsyncMock(return_value={})
    )

    monkeypatch.setattr(
        scan.threat_intel,
        "check_url",
        AsyncMock(
            return_value=SimpleNamespace(
                is_malicious=False, source="mock"
            )
        )
    )

    monkeypatch.setattr(
        scan, "save_scan_history", AsyncMock()
    )

    return manager


def submit(client, payload):
    return client.post(
        ENDPOINT,
        data={
            "decoded_data": payload,
            "deep_scan": "true",
            "multi_scan": "true",
        },
    )


@pytest.mark.parametrize("payload", [
    "javascript:void(0)",
    "data:text/plain,example",
    "vbscript:example",
    "mocha:example",
    "livescript:example",
])
def test_unsafe_scheme_blocked(client, qr_mocks, payload):
    response = submit(client, payload)

    assert response.status_code == 200, response.text

    data = response.json()

    assert any(
        i["type"] == "unsafe_scheme"
        for i in data["indicators"]
    )

    assert data["verdict"].lower() == "high_risk"

    qr_mocks.classify_url.assert_not_awaited()
    qr_mocks.explain_url_async.assert_not_awaited()
    scan.domain_analyzer.analyze.assert_not_awaited()
    scan.threat_intel.check_url.assert_not_awaited()


def test_www_normalization(client, qr_mocks):
    response = submit(client, "www.example.com")

    assert response.status_code == 200, response.text

    calls = qr_mocks.classify_url.await_args_list
    assert calls

    assert all(
        call.args[0] == "https://www.example.com"
        for call in calls
    )

    assert "https://www.example.com" in (
        response.json()["extracted_urls"]
    )


def test_upi_detection(client, qr_mocks):
    response = submit(
        client, "upi://pay?pa=test@example&am=100"
    )

    assert response.status_code == 200, response.text

    assert any(
        i["type"] == "upi_payment"
        for i in response.json()["indicators"]
    )


def test_high_value_upi(client, qr_mocks):
    response = submit(
        client, "upi://pay?pa=test@example&am=50001"
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert any(
        i["type"] == "high_value_upi"
        for i in data["indicators"]
    )

    assert data["verdict"].lower() == "high_risk"


@pytest.mark.parametrize("risk,expected", [
    (0.30, "safe"),
    (0.31, "suspicious"),
    (0.70, "suspicious"),
    (0.71, "high_risk"),
])
def test_qr_risk_threshold(
    client, qr_mocks, risk, expected
):
    qr_mocks.classify_url.return_value = SimpleNamespace(
        indicators=[], risk_score=risk
    )

    response = submit(client, "https://example.com")

    assert response.status_code == 200, response.text

    assert response.json()["verdict"].lower() == expected


def test_whitespace_payload(client, qr_mocks):
    response = submit(client, "   ")
    assert response.status_code == 400


def test_missing_payload(client, qr_mocks):
    response = client.post(
        ENDPOINT,
        data={"deep_scan": "true"},
    )
    assert response.status_code == 400


def test_oversized_payload(client, qr_mocks):
    response = submit(client, "A" * 5001)
    assert response.status_code in (400, 413, 422)


def test_invalid_image(client, qr_mocks):
    response = client.post(
        ENDPOINT,
        files={
            "file": ("invalid.png", b"invalid", "image/png")
        },
    )

    assert response.status_code in (400, 415, 422)


def test_multiple_qr_codes(
    client, qr_mocks, monkeypatch
):
    from app.core import qr_decoder

    monkeypatch.setattr(
        qr_decoder,
        "decode_multiple_qr_codes",
        AsyncMock(return_value=[
            {"data": "Example text", "index": 0},
            {"data": "https://example.com", "index": 1},
        ])
    )

    buffer = BytesIO()
    Image.new("RGB", (256, 256), "white").save(
        buffer, format="PNG"
    )

    response = client.post(
        ENDPOINT,
        files={
            "file": (
                "test.png",
                buffer.getvalue(),
                "image/png"
            )
        },
        data={
            "multi_scan": "true",
            "deep_scan": "true"
        },
    )

    assert response.status_code == 200, response.text

    codes = response.json()["qr_codes"]

    assert len(codes) == 2
    assert codes[0]["payload"] == "Example text"
    assert codes[1]["payload"] == "https://example.com"


def test_malicious_threat_intel(
    client, qr_mocks
):
    scan.threat_intel.check_url.return_value = (
        SimpleNamespace(
            is_malicious=True,
            source="mock"
        )
    )

    response = submit(client, "https://example.com")

    assert response.status_code == 200, response.text

    data = response.json()

    assert any(
        i["type"] == "threat_intel"
        for i in data["indicators"]
    )

    assert data["verdict"].lower() == "high_risk"



def test_qr_rate_limit(client, qr_mocks):
    try:
        for _ in range(10):
            response = submit(client, "Example text")
            assert response.status_code == 200, response.text

        response = submit(client, "Example text")
        assert response.status_code == 429, response.text
    finally:
        scan.limiter.reset()


def test_qr_model_unavailable(client, qr_mocks):
    qr_mocks.classify_qr.side_effect = RuntimeError(
        "Mock model unavailable"
    )
    response = submit(client, "https://example.com")
    assert response.status_code == 200
    data = response.json()
    assert data["verdict"].lower() == "suspicious"
    assert data["risk_score"] >= 0.5
