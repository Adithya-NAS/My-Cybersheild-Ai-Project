"""Offline synthetic tests of API risk policy and preserved model probabilities."""
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4
from app.api.accounts import Identity
import pytest
from app.api import scan
from app.utils import helpers

def classification(score=.1,verdict="safe",probabilities=None,indicators=None):
    return SimpleNamespace(risk_score=score,verdict=verdict,
        confidence=.95,probabilities={"safe":.95,"phishing":.05} if probabilities is None else probabilities,
        indicators=list(indicators or []))

@pytest.mark.parametrize("kind,score,verdict,probs,indicators,intel,expected_risk,expected_verdict",[
    ("text",.1,"safe",None,[],True,.9,"high_risk"),
    ("url",.1,"safe",None,[],True,.9,"high_risk"),
    ("url",.6,"safe",None,[],False,.6,"suspicious"),
    ("text",.1,"safe",None,[{"type":"hybrid_text_evidence","severity":"high"}],False,.5,"suspicious"),
    ("text",.1,"safe",None,[{"type":"keyword_financial","severity":"high"}],False,.1,"safe"),
    ("text",.1,"safe",{},[],False,.5,"suspicious"),
    ("url",.1,"safe",{},[],False,.5,"suspicious"),
    ("text",.96,"high_risk",None,[],True,.96,"high_risk"),
    ("url",.3,"safe",None,[],False,.3,"safe"),
    ("url",.7,"suspicious",None,[],False,.7,"suspicious"),
])
def test_policy(kind,score,verdict,probs,indicators,intel,expected_risk,expected_verdict):
    c=classification(score,verdict,probs,indicators)
    original=dict(c.probabilities)
    v,r,ind=scan._resolve_text_url_risk(c,[object()] if intel else [],kind)
    assert v==expected_verdict and r==pytest.approx(expected_risk)
    assert r==max(ind.metadata["contributions"].values())
    assert c.probabilities==original

@pytest.mark.asyncio
@pytest.mark.parametrize("kind",["text","url"])
async def test_positive_intel_actual_route(kind,monkeypatch):
    c=classification()
    explanation={"predicted_class":"safe","confidence":.95}
    manager=SimpleNamespace(classify_text=AsyncMock(return_value=c),classify_url=AsyncMock(return_value=c),
        explain_text_async=AsyncMock(return_value=explanation),explain_url_async=AsyncMock(return_value=explanation))
    monkeypatch.setattr(scan,"get_model_manager",lambda:manager)
    monkeypatch.setattr(helpers,"extract_urls",lambda _:["https://example.invalid"])
    monkeypatch.setattr(scan.threat_intel,"check_url",AsyncMock(return_value=SimpleNamespace(
        is_malicious=True,source="synthetic_fixture",threat_type="phishing",confidence=.9)))
    monkeypatch.setattr(scan.domain_analyzer,"analyze",AsyncMock(side_effect=RuntimeError("offline fixture")))
    # Direct function calls do not run FastAPI dependency injection.
    current_user=Identity(id=uuid4(),username="fixture-user")
    db=SimpleNamespace(commit=AsyncMock())
    history=AsyncMock()
    monkeypatch.setattr(scan,"save_scan_history",history)
    if kind=="text":
        req=SimpleNamespace(text="Synthetic fixture",language=SimpleNamespace(value="auto"))
        result=await scan.scan_text(req,db,current_user)
    else:
        req=SimpleNamespace(url="https://example.invalid",follow_redirects=False)
        result=await scan.scan_url(req,db,current_user)
    assert result.verdict.value=="high_risk"
    assert result.risk_score==pytest.approx(.9)
    assert result.probabilities=={"safe":.95,"phishing":.05}
    assert result.explanation.predicted_class=="safe"
    assert any(i.type=="text_url_risk_breakdown" for i in result.indicators)
    assert history.await_count==1
    assert history.await_args.kwargs["user_id"]==current_user.id
    db.commit.assert_awaited_once_with()
