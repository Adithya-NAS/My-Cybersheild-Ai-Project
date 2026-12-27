"""Guest access without registered-user access or a reusable guest password."""
import hashlib
import time
import uuid

from fastapi.testclient import TestClient
from app.api.accounts import COOKIE, Credential, GUEST_DIGEST, Session
from app.database import SyncSessionLocal
from app.main import app

API = "/api/v1"
BASE = "http://127.0.0.1:8000"
ORIGIN = "http://127.0.0.1:5174"


def test_guest_session_permissions_and_isolation(client):
    def browser():
        return TestClient(app, base_url=BASE, headers={"Origin": ORIGIN})

    def guest(c):
        response = c.post(API + "/auth/guest")
        assert response.status_code == 201, response.text
        assert response.headers["cache-control"] == "no-store"
        cookie = response.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=strict" in cookie
        assert "max-age=" not in cookie and "expires=" not in cookie
        user = response.json()
        assert user["is_guest"] is True
        c.headers["X-CS-Account"] = user["id"]
        assert c.get(API + "/auth/me").json() == user
        return user

    a, b, registered = browser(), browser(), browser()
    try:
        assert a.post(API + "/auth/guest", headers={"Origin": "https://invalid.example"}).status_code == 403
        registration = registered.post(API + "/auth/register", json={
            "username": "guest-test-owner-" + uuid.uuid4().hex[:12],
            "password": "guest-test-owner-password-01", "remember": False,
        })
        assert registration.status_code == 201, registration.text
        owner = registration.json()
        assert owner["is_guest"] is False
        registered.headers["X-CS-Account"] = owner["id"]
        ga, gb = guest(a), guest(b)
        assert len({ga["id"], gb["id"], owner["id"]}) == 3
        assert a.get(API + "/history").json()["total"] == 0
        scan = a.post(API + "/scan/text", json={"text": "Hello from an isolated guest session."})
        assert scan.status_code == 200, scan.text
        scan_id = scan.json()["scan_id"]
        assert a.get(API + "/history/" + scan_id).status_code == 200
        for other in (b, registered):
            assert other.get(API + "/history").json()["total"] == 0
            assert other.get(API + "/history/" + scan_id).status_code == 404
            assert other.delete(API + "/history/" + scan_id).status_code == 404
        assert a.get(API + "/history", headers={"X-CS-Account": owner["id"]}).status_code == 401
        for route in ("/stats/overview", "/stats/summary", "/stats/detailed", "/stats/trends?days=7&interval=day"):
            result = a.get(API + route)
            assert result.status_code == 200, result.text
        assert a.get(API + "/stats/overview").json()["total_scans"] == 1
        assert b.get(API + "/stats/overview").json()["total_scans"] == 0
        report = {"id":"guest-report","name":"Guest test report","type":"csv","scope":"all","status":"pending","filters":{}}
        assert a.put(API + "/account/reports", json={"revision":0,"reports":[report]}).status_code == 200
        assert a.get(API + "/account/reports").json()["reports"] == [report]
        for other in (b, registered):
            assert other.get(API + "/account/reports").json()["reports"] == []
        with SyncSessionLocal() as db:
            cred = db.get(Credential, uuid.UUID(ga["id"]))
            assert cred.password_digest == GUEST_DIGEST
            sess = db.get(Session, hashlib.sha256(a.cookies.get(COOKIE).encode()).hexdigest())
            assert 0 < sess.expiry - time.time() <= 12*3600
        assert a.post(API + "/auth/password",json={"current":"arbitrary-password","new":"another-password"}).status_code == 403
        assert b.post(API + "/auth/login",json={"username":ga["username"],"password":"arbitrary-password"}).status_code == 401
        assert a.post(API + "/auth/logout").status_code == 204
        assert a.get(API + "/auth/me").status_code == 401
        fresh = guest(a)
        assert fresh["id"] != ga["id"]
        assert a.get(API + "/history").json()["total"] == 0
        assert a.get(API + "/history/" + scan_id).status_code == 404
        assert a.get(API + "/account/reports").json()["reports"] == []
        token = b.cookies.get(COOKIE)
        with SyncSessionLocal() as db:
            session = db.get(Session, hashlib.sha256(token.encode()).hexdigest())
            session.expiry = 1
            db.commit()
        assert b.get(API + "/auth/me").status_code == 401
        assert registered.get(API + "/auth/me").json() == owner
    finally:
        for c in (a,b,registered):
            c.close()
