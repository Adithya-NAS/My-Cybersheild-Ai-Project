"""Actual authenticated API test against a verified isolated SQLite database."""
import hashlib
import uuid

from fastapi.testclient import TestClient
from sqlalchemy import select
from app.api.accounts import COOKIE, Credential, Session
from app.database import SyncSessionLocal
from app.main import app
from app.models.scan_history import ScanHistory

ORIGIN = "http://127.0.0.1:5174"
BASE = "http://127.0.0.1:8000"
API = "/api/v1"
PW = "test-only-strong-password-01"
NEW_PW = "test-only-strong-password-02"


def test_account_isolation_and_sessions(client):
    # client fixture initializes actual application and temporary test database.
    def browser():
        return TestClient(app, base_url=BASE, headers={"Origin": ORIGIN})

    def authenticate(c, username, password=PW, register=False, remember=True):
        r = c.post(API + ("/auth/register" if register else "/auth/login"),
                   json={"username": username, "password": password, "remember": remember})
        assert r.status_code == (201 if register else 200), (r.status_code, r.text)
        assert "httponly" in r.headers["set-cookie"].lower()
        assert "samesite=strict" in r.headers["set-cookie"].lower()
        assert ("max-age=2592000" in r.headers["set-cookie"].lower()) == remember
        user = r.json()
        c.headers["X-CS-Account"] = user["id"]
        assert c.get(API + "/auth/me").json() == user
        return user

    a_name, b_name = "user-a-" + uuid.uuid4().hex[:12], "user-b-" + uuid.uuid4().hex[:12]
    a, b, other, anonymous = browser(), browser(), browser(), browser()
    try:
        assert anonymous.get(API + "/history").status_code == 401
        assert anonymous.get(API + "/stats/overview").status_code == 401
        assert anonymous.get(API + "/account/reports").status_code == 401
        assert anonymous.post(API + "/scan/text", json={"text":"local test"}).status_code == 401
        assert anonymous.post(API + "/auth/register", headers={"Origin":"https://invalid.example"},
                              json={"username":a_name,"password":PW}).status_code == 403
        ua = authenticate(a, a_name, register=True)
        ub = authenticate(b, b_name, register=True, remember=False)
        assert ua["id"] != ub["id"]
        assert a.post(API + "/auth/login", json={"username":a_name, "password":"wrong-test-password"}).status_code == 401
        assert a.post(API + "/auth/login", json={"username":a_name, "password":PW},
                      headers={"Origin":"https://invalid.example"}).status_code == 403
        assert a.get(API + "/history", headers={"X-CS-Account":ub["id"]}).status_code == 401
        assert a.get(API + "/history", headers={"Origin":"https://invalid.example"}).status_code == 403
        # Production inference route: no external URL or payment, actual save + ID mapping.
        scanned = a.post(API + "/scan/text", json={"text":"Hello. See you tomorrow at the library."})
        assert scanned.status_code == 200, scanned.text
        aid = scanned.json()["scan_id"]
        assert a.get(API + "/history/" + aid).status_code == 200
        # Additional B and anonymous history fixtures simulate legacy stored rows.
        bid, legacy_id = uuid.uuid4(), uuid.uuid4()
        with SyncSessionLocal() as db:
            for rec_id, owner in ((bid, uuid.UUID(ub["id"])), (legacy_id, None)):
                db.add(ScanHistory(id=rec_id, user_id=owner, scan_type="text",
                    input_hash=hashlib.sha256(str(rec_id).encode()).hexdigest(),
                    verdict="safe", risk_score=0.1, confidence=0.9, extracted_text="isolated fixture",
                    indicators_json=[], recommended_actions_json=[], extracted_urls_json=[], processing_time_ms=2))
            db.commit()
            credential = db.get(Credential, uuid.UUID(ua["id"]))
            assert credential.password_digest != PW and len(credential.password_digest) == 128
            cookie = a.cookies.get(COOKIE)
            session = db.get(Session, hashlib.sha256(cookie.encode()).hexdigest())
            assert session is not None and session.token_hash != cookie
        assert a.get(API + "/history").json()["total"] == 1
        assert b.get(API + "/history").json()["total"] == 1
        assert a.get(API + "/history/" + str(bid)).status_code == 404
        assert a.get(API + "/history/" + str(legacy_id)).status_code == 404
        assert b.get(API + "/history/" + aid).status_code == 404
        assert a.delete(API + "/history/" + str(bid)).status_code == 404
        for c in (a,b):
            assert c.get(API + "/stats/overview").json()["total_scans"] == 1
            assert c.get(API + "/stats/summary").json()["total_scans"] == 1
            assert c.get(API + "/stats/detailed").json()["overview"]["total_scans"] == 1
            trends = c.get(API + "/stats/trends?days=7&interval=day")
            assert trends.status_code == 200, trends.text
            assert sum(x["total"] for x in trends.json()["trends"]) == 1
        # Independent browser login to the same account.
        assert authenticate(other,a_name)["id"] == ua["id"]
        assert other.get(API + "/history/" + aid).status_code == 200
        report = {"id":"report-test","name":"Account A report","type":"csv","scope":"all","status":"pending","filters":{}}
        assert a.put(API + "/account/reports", json={"revision":0,"reports":[report]}).status_code == 200
        assert other.get(API + "/account/reports").json()["reports"] == [report]
        assert b.get(API + "/account/reports").json()["reports"] == []
        assert other.put(API + "/account/reports", json={"revision":0,"reports":[]}).status_code == 409
        # Mutations need the trusted Origin + matching account ID.
        assert a.delete(API + "/history", headers={"Origin":"https://invalid.example"}).status_code == 403
        assert a.delete(API + "/history").status_code == 204
        assert a.get(API + "/history").json()["total"] == 0
        assert b.get(API + "/history").json()["total"] == 1
        with SyncSessionLocal() as db:
            assert db.get(ScanHistory,legacy_id) is not None
        # Password change revokes all of A's sessions, not B's.
        assert a.post(API + "/auth/password",json={"current":PW,"new":NEW_PW}).status_code == 204
        assert other.get(API + "/auth/me").status_code == 401
        assert b.get(API + "/auth/me").status_code == 200
        assert a.post(API + "/auth/login",json={"username":a_name,"password":PW}).status_code == 401
        assert authenticate(a,a_name,NEW_PW)["id"] == ua["id"]
        assert a.post(API + "/auth/logout").status_code == 204
        assert a.get(API + "/auth/me").status_code == 401
        # Expired sessions cannot be used, even if the old cookie remains in the browser.
        token = b.cookies.get(COOKIE)
        with SyncSessionLocal() as db:
            session = db.get(Session,hashlib.sha256(token.encode()).hexdigest())
            session.expiry = 1
            db.commit()
        assert b.get(API + "/auth/me").status_code == 401
    finally:
        for c in (a,b,other,anonymous): c.close()
