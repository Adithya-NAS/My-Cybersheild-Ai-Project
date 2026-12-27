"""Synthetic regression tests for actual frozen image risk fusion."""
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from PIL import Image
from app.api import scan
from app.core import image_fusion_bridge
from app.utils import helpers

def submit(client, monkeypatch, p, text=None, urls=(), unavailable=False):
    raw = BytesIO()
    Image.new("RGB", (64,64), "white").save(raw,format="PNG")
    pred = "phishing" if p >= image_fusion_bridge.THRESHOLD else "legitimate"
    inference = {"status":"ok","phishing":p,"legitimate":1-p,"prediction":pred,
                 "ocr_text":"PRIVATE_FIXTURE","ocr_status":"success"}
    if unavailable:
        inference = {"status":"unavailable"}
    monkeypatch.setattr(image_fusion_bridge,"classify_image",AsyncMock(return_value=inference))
    history=AsyncMock()
    monkeypatch.setattr(scan,"save_scan_history",history)
    def rating(s):
        return SimpleNamespace(risk_score=s,probabilities={"fixture":1},verdict="high_risk" if s>.7 else "suspicious")
    manager=SimpleNamespace(classify_text=AsyncMock(return_value=rating(text or 0)),
        classify_url=AsyncMock(side_effect=[rating(x) if isinstance(x,(float,int)) else x for x in urls]))
    monkeypatch.setattr(scan,"get_model_manager",lambda:manager)
    monkeypatch.setattr(helpers,"extract_urls",lambda x:["https://example.invalid/"+str(i) for i in range(len(urls))])
    scan.limiter.reset()
    try:
        r=client.post("/api/v1/scan/image",files={"file":("fixture.png",raw.getvalue(),"image/png")},
                      data={"analyze_text":str(text is not None).lower(),"extract_urls":str(bool(urls)).lower()})
    finally:
        scan.limiter.reset()
    assert r.status_code==200,r.text
    assert "PRIVATE_FIXTURE" not in r.text and "example.invalid" not in r.text
    assert history.await_count==1
    d=r.json()
    assert "PRIVATE_FIXTURE" not in history.await_args.args[3].model_dump_json()
    m=next(i["metadata"] for i in d["indicators"] if i["type"]=="image_risk_breakdown")
    assert m["rule"]=="max"
    assert m["overall_risk_score"]==pytest.approx(d["risk_score"])
    assert d["risk_score"]==pytest.approx(max(x for x in [m["image_policy_score"],m["text_score"],m["url_score"]] if x is not None))
    if unavailable:
        assert d["probabilities"] is None
    else:
        assert d["probabilities"]["phishing"]==pytest.approx(p)
        assert d["probabilities"]["legitimate"]==pytest.approx(1-p)
    return d,m

@pytest.mark.parametrize("p,text,urls,expected,driver,verdict",[
    (.037,.941,(),.941,"ocr_text","high_risk"),
    (.037,.65,(.941,),.941,"ocr_url","high_risk"),
    (.037,None,(),.5,"image_policy","suspicious"),
    (.4254953337349451,None,(),.71,"image_policy","high_risk"),
    (.037,None,(.941,RuntimeError("fixture unavailable")),.941,"ocr_url","high_risk"),
    (.037,None,(RuntimeError("first fixture unavailable"),.941),.941,"ocr_url","high_risk"),
    (.037,None,(RuntimeError("all unavailable"),),.5,"image_policy","suspicious"),
    (.037,None,(0.,),.5,"image_policy","suspicious"),
])
def test_contributions(client,monkeypatch,p,text,urls,expected,driver,verdict):
    d,m=submit(client,monkeypatch,p,text,urls)
    assert d["risk_score"]==pytest.approx(expected)
    assert d["verdict"].lower()==verdict
    assert driver in m["dominant_sources"]
    assert m["text_score"]==text
    assert m["url_score"]==max((x for x in urls if isinstance(x,(float,int))),default=None)
    assert m["url_scored_count"]==sum(isinstance(x,(float,int)) for x in urls)
    assert m["url_analysis_incomplete"]==any(isinstance(x,Exception) for x in urls)

def test_unavailable(client,monkeypatch):
    d,m=submit(client,monkeypatch,.037,unavailable=True)
    assert d["verdict"].lower()=="suspicious"
    assert m["text_score"] is None and m["url_score"] is None

def test_tied_sources(client,monkeypatch):
    d,m=submit(client,monkeypatch,.037,.941,(.941,))
    assert set(m["dominant_sources"])=={"ocr_text","ocr_url"}


def test_attempt_counts(client,monkeypatch):
    d,m=submit(client,monkeypatch,.037,None,(RuntimeError("fixture"),.941))
    assert m["url_attempted_count"]==2 and m["url_failed_count"]==1
    assert m["url_scored_count"]==1 and m["url_analysis_incomplete"] is True
