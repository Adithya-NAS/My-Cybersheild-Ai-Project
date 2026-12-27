"""Local-only authentication for Cyber Shield AI; account-owned server-side data."""
import asyncio
from collections import deque
import hashlib
import hmac
import json
import re
import secrets
import time
import uuid
from dataclasses import dataclass

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import ForeignKey, Integer, JSON, String, Uuid, delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column
from starlette.concurrency import run_in_threadpool

from app.api import router as api_router
from app.config import settings
from app.database import Base, get_async_session
from app.models.scan_history import User

COOKIE = "cs_local_session_v1"
# Sentinel is deliberately not a valid scrypt digest. Guests have no password.
GUEST_DIGEST = "!guest-session-v1!"
ALLOWED_ORIGINS = frozenset(
    f"http://{host}:{port}"
    for host in ("127.0.0.1", "localhost")
    for port in (5174, 5173)
)
HOSTS = {"127.0.0.1", "localhost"}
NAME_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{2,39}\Z")
TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{43}\Z")
router = APIRouter(prefix="/auth", tags=["Accounts"])
reports_router = APIRouter(prefix="/account/reports", tags=["Account reports"])


class Credential(Base):
    __tablename__ = "cs_account_credentials_v1"
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"), primary_key=True)
    username: Mapped[str] = mapped_column(String(40), unique=True, nullable=False)
    salt: Mapped[str] = mapped_column(String(32), nullable=False)
    password_digest: Mapped[str] = mapped_column(String(128), nullable=False)


class Session(Base):
    __tablename__ = "cs_account_sessions_v1"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"), index=True)
    expiry: Mapped[int] = mapped_column(Integer, index=True)


class AccountReports(Base):
    __tablename__ = "cs_account_reports_v1"
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"), primary_key=True)
    revision: Mapped[int] = mapped_column(Integer, default=0)
    reports: Mapped[list] = mapped_column(JSON, default=list)


@dataclass(frozen=True)
class Identity:
    id: uuid.UUID
    username: str
    is_guest: bool = False


def _local(request: Request, mutation: bool = False):
    if request.url.hostname not in HOSTS:
        raise HTTPException(403, "Local account service only")
    origin = request.headers.get("origin")
    if (origin is not None and origin not in ALLOWED_ORIGINS) or (mutation and origin not in ALLOWED_ORIGINS):
        raise HTTPException(403, "Untrusted request origin")
    if origin and origin.split("://", 1)[1].split(":", 1)[0] != request.url.hostname:
        raise HTTPException(403, "Use the same localhost address for frontend and backend")


async def _json(request: Request, limit: int = 8192) -> dict:
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "JSON required")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, "Request too large")
        data.extend(chunk)
    try:
        obj = json.loads(data)
    except (ValueError, UnicodeError, RecursionError):
        raise HTTPException(400, "Invalid JSON") from None
    if not isinstance(obj, dict):
        raise HTTPException(400, "Invalid request")
    return obj


def _credentials(data: dict):
    name, password = data.get("username"), data.get("password")
    if not isinstance(name, str) or not isinstance(password, str):
        raise HTTPException(400, "Username and password are required")
    name = name.strip().lower()
    if not NAME_RE.fullmatch(name):
        raise HTTPException(400, "Username must be 3-40 letters, numbers, dots, underscores or hyphens")
    _password_format(password)
    return name, password


def _password_format(password):
    if not isinstance(password, str) or not 12 <= len(password) <= 128:
        raise HTTPException(400, "Password must contain 12-128 characters")
    try:
        password.encode("utf-8")
    except UnicodeError:
        raise HTTPException(400, "Invalid password") from None


# Bounded local authentication rate and CPU/memory use. In-memory per process,
# not a distributed production rate limiter.
_attempts = deque()
_guest_attempts = deque()
_hash_lock = asyncio.Semaphore(2)


def _rate(attempts=_attempts):
    now = time.monotonic()
    while attempts and attempts[0] <= now - 60:
        attempts.popleft()
    if len(attempts) >= 12:
        raise HTTPException(429, "Too many account attempts. Wait one minute.")
    attempts.append(now)


def _derive(password, salt):
    return hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt),
                          n=2**15, r=8, p=3, dklen=64, maxmem=96*1024*1024).hex()


async def _hash(password, salt):
    async with _hash_lock:
        return await run_in_threadpool(_derive, password, salt)


def _token_hash(token):
    return hashlib.sha256(token.encode("ascii")).hexdigest()


async def _identity(request, db):
    _local(request, request.method not in ("GET", "HEAD", "OPTIONS"))
    token = request.cookies.get(COOKIE, "")
    if not TOKEN_RE.fullmatch(token):
        raise HTTPException(401, "Sign in required")
    row = (await db.execute(
        select(Credential.user_id, Credential.username, Credential.password_digest == GUEST_DIGEST)
        .join(Session, Session.user_id == Credential.user_id)
        .where(Session.token_hash == _token_hash(token), Session.expiry > int(time.time()))
    )).first()
    if row is None:
        raise HTTPException(401, "Session expired. Sign in again.")
    return Identity(row[0], row[1], bool(row[2]))


async def require_user(request: Request, db: AsyncSession = Depends(get_async_session)) -> Identity:
    user = await _identity(request, db)
    # Tabs share browser cookies. A stale tab must not read/write a different user's
    # data after another tab signs in with a different account.
    if request.headers.get("x-cs-account") != str(user.id):
        raise HTTPException(401, "Account session changed. Sign in again.")
    return user


def _public(user: Identity):
    return {"id": str(user.id), "username": user.username, "is_guest": user.is_guest}


async def _revoke_cookie(request, db):
    old = request.cookies.get(COOKIE, "")
    if TOKEN_RE.fullmatch(old):
        await db.execute(delete(Session).where(Session.token_hash == _token_hash(old)))


async def _issue(request, response, db, user, remember):
    await _revoke_cookie(request, db)
    now = int(time.time())
    duration = 30*86400 if remember else 12*3600
    token = secrets.token_urlsafe(32)
    await db.execute(delete(Session).where(Session.expiry <= now))
    db.add(Session(token_hash=_token_hash(token), user_id=user.id, expiry=now+duration))
    await db.commit()
    response.set_cookie(COOKIE, token, max_age=duration if remember else None,
                        httponly=True, samesite="strict", secure=False, path="/api")
    response.headers["Cache-Control"] = "no-store"
    return _public(user)


@router.post("/register", status_code=201)
async def register(request: Request, response: Response, db: AsyncSession = Depends(get_async_session)):
    _local(request, True)
    _rate()
    data = await _json(request)
    name, password = _credentials(data)
    salt = secrets.token_hex(16)
    digest = await _hash(password, salt)
    user = User(id=uuid.uuid4(), email_hash=secrets.token_hex(32), preferences_json={})
    db.add(user)
    try:
        await db.flush()
        db.add(Credential(user_id=user.id, username=name, salt=salt, password_digest=digest))
        db.add(AccountReports(user_id=user.id, revision=0, reports=[]))
        await db.flush()
        return await _issue(request, response, db, Identity(user.id, name), data.get("remember") is True)
    except IntegrityError:
        await db.rollback()
        raise HTTPException(409, "Username unavailable") from None


@router.post("/guest", status_code=201)
async def guest(request: Request, response: Response, db: AsyncSession = Depends(get_async_session)):
    _local(request, True)
    _rate(_guest_attempts)
    # Each passwordless session owns new data; do not reuse any anonymous or
    # registered account ID. Guest sessions never get persistent cookies.
    name = "guest-" + secrets.token_hex(12)
    user = User(id=uuid.uuid4(), email_hash=secrets.token_hex(32), preferences_json={})
    db.add(user)
    try:
        await db.flush()
        db.add(Credential(user_id=user.id, username=name, salt=secrets.token_hex(16),
                          password_digest=GUEST_DIGEST))
        db.add(AccountReports(user_id=user.id, revision=0, reports=[]))
        await db.flush()
        return await _issue(request, response, db, Identity(user.id, name, True), False)
    except IntegrityError:
        await db.rollback()
        raise HTTPException(409, "Guest session unavailable. Try again.") from None


@router.post("/login")
async def login(request: Request, response: Response, db: AsyncSession = Depends(get_async_session)):
    _local(request, True)
    _rate()
    data = await _json(request)
    name, password = _credentials(data)
    account = (await db.execute(select(Credential).where(Credential.username == name))).scalar_one_or_none()
    digest = await _hash(password, account.salt if account else "00"*16)
    if account is None or account.password_digest == GUEST_DIGEST or not hmac.compare_digest(digest, account.password_digest):
        raise HTTPException(401, "Incorrect username or password")
    # Acquire an account write lock and recheck the digest before issuing a session;
    # password changes cannot be bypassed by a concurrent old-password login.
    locked = await db.execute(update(Credential)
        .where(Credential.user_id == account.user_id, Credential.password_digest == digest)
        .values(password_digest=digest))
    if locked.rowcount != 1:
        raise HTTPException(401, "Incorrect username or password")
    return await _issue(request, response, db, Identity(account.user_id, name), data.get("remember") is True)


@router.get("/me")
async def me(request: Request, response: Response, db: AsyncSession = Depends(get_async_session)):
    response.headers["Cache-Control"] = "no-store"
    return _public(await _identity(request, db))


@router.post("/logout", status_code=204)
async def logout(request: Request, user: Identity = Depends(require_user), db: AsyncSession = Depends(get_async_session)):
    await _revoke_cookie(request, db)
    await db.commit()
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.delete_cookie(COOKIE, path="/api", httponly=True, samesite="strict")
    return response


@router.post("/password", status_code=204)
async def change_password(request: Request, user: Identity = Depends(require_user), db: AsyncSession = Depends(get_async_session)):
    if user.is_guest:
        raise HTTPException(403, "Guest sessions have no password")
    _rate()
    data = await _json(request)
    current, new = data.get("current"), data.get("new")
    _password_format(current)
    _password_format(new)
    account = await db.get(Credential, user.id)
    if account is None or not hmac.compare_digest(await _hash(current, account.salt), account.password_digest):
        raise HTTPException(403, "Incorrect current password")
    old_digest = account.password_digest
    salt = secrets.token_hex(16)
    digest = await _hash(new, salt)
    result = await db.execute(update(Credential).where(Credential.user_id == user.id, Credential.password_digest == old_digest)
                              .values(salt=salt, password_digest=digest))
    if result.rowcount != 1:
        raise HTTPException(409, "Password changed elsewhere. Sign in again.")
    await db.execute(delete(Session).where(Session.user_id == user.id))
    await db.commit()
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.delete_cookie(COOKIE, path="/api", httponly=True, samesite="strict")
    return response


@reports_router.get("")
async def list_reports(response: Response, user: Identity = Depends(require_user), db: AsyncSession = Depends(get_async_session)):
    row = await db.get(AccountReports, user.id)
    if row is None:
        raise HTTPException(503, "Account reports unavailable")
    response.headers["Cache-Control"] = "no-store"
    return {"revision": row.revision, "reports": row.reports}


@reports_router.put("")
async def put_reports(request: Request, response: Response, user: Identity = Depends(require_user), db: AsyncSession = Depends(get_async_session)):
    # Account-local report documents; the existing report generator fetches only
    # that user's real history. Revision prevents stale browser overwrites.
    obj = await _json(request, 8*1024*1024)
    revision, reports = obj.get("revision"), obj.get("reports")
    if type(revision) is not int or not 0 <= revision < 2**31-1 or not isinstance(reports, list) or len(reports) > 100:
        raise HTTPException(400, "Invalid report collection (maximum 100 reports)")
    ids = set()
    for report in reports:
        if (not isinstance(report, dict) or not isinstance(report.get("id"), str)
            or not 1 <= len(report["id"]) <= 128 or report["id"] in ids
            or not isinstance(report.get("name"), str) or not 1 <= len(report["name"]) <= 256
            or report.get("type") not in ("pdf", "csv")
            or report.get("scope") not in ("all", "filtered", "date_range")
            or report.get("status") not in ("pending", "ready", "failed")
            or not isinstance(report.get("filters"), dict)):
            raise HTTPException(400, "Invalid report")
        ids.add(report["id"])
    # Conditional update avoids lost writes from concurrent browser sessions.
    result = await db.execute(update(AccountReports)
        .where(AccountReports.user_id == user.id, AccountReports.revision == revision)
        .values(revision=revision+1, reports=reports))
    if result.rowcount != 1:
        raise HTTPException(409, "Reports changed in another browser. Refresh and try again.")
    await db.commit()
    response.headers["Cache-Control"] = "no-store"
    return {"revision": revision+1}


api_router.include_router(router, prefix=f"/{settings.API_VERSION}")
api_router.include_router(reports_router, prefix=f"/{settings.API_VERSION}")
