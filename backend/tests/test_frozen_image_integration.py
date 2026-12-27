"""Frozen Image API integration regressions; no real URLs or locked samples."""
import json
from io import BytesIO
from unittest.mock import AsyncMock
import pytest
from PIL import Image
from app.api import scan
from app.core import image_fusion_bridge

def png():
    b=BytesIO(); Image.new("RGB",(384,384),"white").save(b,format="PNG"); return b.getvalue()

def submit(client,data=None):
    return client.post("/api/v1/scan/image",files={"file":("test.png",png() if data is None else data,"image/png")},
                       data={"analyze_text":"false","extract_urls":"false"})

@pytest.mark.parametrize("p,expected",[(.2,"suspicious"),(.4254953337349451,"high_risk"),(.95,"high_risk")])
def test_frozen_threshold_and_privacy(client,monkeypatch,p,expected):
    pred="phishing" if p>=image_fusion_bridge.THRESHOLD else "legitimate"
    monkeypatch.setattr(image_fusion_bridge,"classify_image",AsyncMock(return_value={"status":"ok","phishing":p,"legitimate":1-p,"prediction":pred,"ocr_text":"PRIVATE_SYNTHETIC_CONTENT","ocr_status":"success"}))
    history=AsyncMock(); monkeypatch.setattr(scan,"save_scan_history",history)
    r=submit(client); assert r.status_code==200,r.text
    d=r.json()
    assert d["verdict"].lower()==expected
    assert d["probabilities"]["phishing"]==pytest.approx(p)
    assert d["probabilities"]["legitimate"]==pytest.approx(1-p)
    assert "PRIVATE_SYNTHETIC_CONTENT" not in r.text
    assert d["extracted_text"] is None
    assert history.await_count==1
    assert "PRIVATE_SYNTHETIC_CONTENT" not in history.await_args.args[3].model_dump_json()

def test_unavailable_not_safe(client,monkeypatch):
    monkeypatch.setattr(image_fusion_bridge,"classify_image",AsyncMock(return_value={"status":"unavailable"}))
    monkeypatch.setattr(scan,"save_scan_history",AsyncMock())
    r=submit(client); assert r.status_code==200,r.text
    assert r.json()["verdict"].lower()=="suspicious"
    assert r.json()["probabilities"] is None

def test_invalid_image_rejected(client,monkeypatch):
    monkeypatch.setattr(scan,"save_scan_history",AsyncMock())
    r=submit(client,b"not an image")
    assert r.status_code in (400,413,415,422)

def test_worker_api_real_synthetic(client,monkeypatch):
    monkeypatch.setattr(scan,"save_scan_history",AsyncMock())
    r=submit(client); assert r.status_code==200,r.text
    d=r.json()
    assert any(i["type"]=="image_fusion_candidate" for i in d["indicators"]),r.text
    assert abs(sum(d["probabilities"].values())-1)<1e-5
    assert d["verdict"].lower() in ("suspicious","high_risk")

def test_qr_real_generated_upload_and_manual(client,monkeypatch):
    from types import SimpleNamespace
    import qrcode
    payload="Cyber Shield local verification example"
    model=SimpleNamespace(
        classify_qr=AsyncMock(return_value=SimpleNamespace(verdict="safe",risk_score=.1,confidence=.9,probabilities={"benign":.9,"malicious":.05,"tampered":.05},indicators=[])),
        classify_text=AsyncMock(return_value=SimpleNamespace(verdict="safe",risk_score=.1,confidence=.9,probabilities={"safe":.9},indicators=[])),
        explain_text_async=AsyncMock(return_value=None),
        explain_url_async=AsyncMock(return_value=None),
    )
    monkeypatch.setattr(scan,"get_model_manager",lambda:model)
    monkeypatch.setattr(scan,"save_scan_history",AsyncMock())
    b=BytesIO();qrcode.make(payload).save(b,format="PNG")
    scan.limiter.reset()
    try:
        r=client.post("/api/v1/scan/qr",files={"file":("generated.png",b.getvalue(),"image/png")},data={"multi_scan":"true","deep_scan":"false"})
        assert r.status_code==200,r.text
        assert r.json()["qr_codes"][0]["payload"]==payload
        r=client.post("/api/v1/scan/qr",data={"decoded_data":payload,"multi_scan":"true","deep_scan":"false"})
        assert r.status_code==200,r.text
        assert r.json()["qr_codes"][0]["payload"]==payload
    finally:
        scan.limiter.reset()

