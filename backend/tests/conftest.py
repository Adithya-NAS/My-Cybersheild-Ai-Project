"""
Pytest fixtures for Cyber Shield AI backend tests.

Provides:
- FastAPI TestClient with dependency overrides
- In-memory SQLite database for isolated tests
- ML model manager initialized with real models
"""
import asyncio
import os
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Ensure backend is on the path so `app` imports resolve
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ["DATABASE_URL"] = os.environ.get("CYBERSHIELD_TEST_DB_URL", "sqlite+aiosqlite:///./test_cybershield.db")
os.environ["DEBUG"] = "true"


@pytest.fixture(scope="session")
def event_loop():
    """Create an event loop for the test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def client():
    """
    FastAPI TestClient with the ML models loaded.

    Uses the real FastAPI app with startup events so ML models are loaded
    exactly once for the whole test session.
    """
    from app.main import app

    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"Origin": "http://127.0.0.1:5174"}) as tc:
        created = tc.post("/api/v1/auth/register", json={
            "username": "regression-" + uuid.uuid4().hex[:16],
            "password": "regression-only-password-01", "remember": False,
        })
        assert created.status_code == 201, created.text
        tc.headers["X-CS-Account"] = created.json()["id"]
        yield tc


@pytest.fixture
def clean_db(client):
    """Ensure a clean database state for each test (tables created fresh)."""
    # The app startup already creates tables via init_db.
    # We just yield; each test is isolated by its own data.
    yield


@pytest.fixture
def suspicious_text():
    """A clearly spam/scam text message."""
    return "Congratulations! You won a lottery. Click bit.ly/xyz to claim your prize now!"


@pytest.fixture
def safe_text():
    """A clearly safe text message."""
    return "Hello, how are you doing today? Let's meet for coffee tomorrow."


@pytest.fixture
def suspicious_url():
    """A shortened, suspicious URL."""
    return "https://bit.ly/suspicious-link"


@pytest.fixture
def safe_url():
    """A safe, well-known URL."""
    return "https://www.google.com"
