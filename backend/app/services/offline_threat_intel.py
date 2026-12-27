"""Local threat-reputation snapshots and short-lived positive cache.

No candidate URL is ever opened by this module. Updates fetch only fixed
provider data endpoints. Keys are never written to the local SQLite file.
"""
from __future__ import annotations

import asyncio
import csv
import gzip
import hashlib
import io
import ipaddress
import json
import math
import os
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit, quote

DB = Path(__file__).resolve().parents[3] / "data" / "threat_intel" / "offline.sqlite3"
MAX_BYTES = 96 * 1024 * 1024
FEED_TTL = 24 * 3600  # local conservative policy; refresh more often when online
SOURCES = ("phishtank", "urlhaus", "abuseipdb")


def ip_key(value):
    try:
        ip = ipaddress.ip_address(value.strip())
        return str(ip) if ip.is_global else None
    except (ValueError, AttributeError):
        return None


def url_key(value):
    # Conservative URL identity; no host-wide blocking, redirects or DNS.
    try:
        value = value.strip()
        if len(value) > 16384 or any(ord(c) < 33 or ord(c) == 127 for c in value) or "\\" in value:
            return None
        p = urlsplit(value)
        if p.scheme.lower() not in ("http", "https") or not p.hostname or p.username is not None or p.password is not None:
            return None
        host = p.hostname.encode("idna").decode("ascii").lower()
        port = p.port
        if ":" in host:
            host = "[" + host + "]"
        if port is not None and (p.scheme.lower(), port) not in (("http", 80), ("https", 443)):
            host += ":" + str(port)
        return urlunsplit((p.scheme.lower(), host, p.path or "/", p.query, p.fragment))
    except (ValueError, UnicodeError, AttributeError):
        return None


def key(kind, value):
    if kind == "url":
        normalized = url_key(value)
    elif kind == "ip":
        normalized = ip_key(value)
    elif kind == "domain":
        try:
            normalized = value.strip().rstrip(".").encode("idna").decode("ascii").lower()
            if not re.fullmatch(r"[a-z0-9.-]{1,253}", normalized):
                return None
        except (AttributeError, UnicodeError):
            return None
    else:
        return None
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest() if normalized else None


def literal_host(kind, value):
    if kind == "url":
        normalized = url_key(value)
        return ip_key(urlsplit(normalized).hostname) if normalized else None
    return ip_key(value)


def timestamp(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


class Store:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else Path(os.environ.get("CYBERSHIELD_OFFLINE_DB", str(DB)))

    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=2)
        try:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS snapshot (
              source TEXT PRIMARY KEY, fetched REAL NOT NULL,
              expires REAL NOT NULL, entries INTEGER NOT NULL, digest TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS feed (
              source TEXT NOT NULL, kind TEXT NOT NULL, digest TEXT NOT NULL,
              threat TEXT NOT NULL, confidence REAL NOT NULL,
              PRIMARY KEY(source,kind,digest)
            );
            CREATE INDEX IF NOT EXISTS ix_feed_lookup ON feed(kind,digest);
            CREATE TABLE IF NOT EXISTS positive_cache (
              kind TEXT NOT NULL, digest TEXT NOT NULL, source TEXT NOT NULL,
              threat TEXT NOT NULL, confidence REAL NOT NULL, checked REAL NOT NULL,
              expires REAL NOT NULL, PRIMARY KEY(kind,digest,source)
            );
            """)
            return conn
        except Exception:
            conn.close()
            raise

    def replace_feed(self, source, rows, fetched, digest):
        if source not in SOURCES or not rows:
            raise ValueError("Empty or unrecognized snapshot")
        now = time.time()
        if not now - FEED_TTL < fetched <= now + 300:
            raise ValueError("Snapshot outside freshness window")
        with closing(self.connect()) as c, c:
            c.execute("DELETE FROM feed WHERE source=?", (source,))
            c.executemany("INSERT INTO feed VALUES (?,?,?,?,?)",
                          ((source, *r) for r in rows))
            c.execute("INSERT OR REPLACE INTO snapshot VALUES (?,?,?,?,?)",
                      (source, fetched, fetched + FEED_TTL, len(rows), digest))
        return len(rows)

    def lookup(self, kind, value, now=None):
        now = time.time() if now is None else now
        digest = key(kind, value)
        candidates = [(kind, digest)] if digest else []
        ip = literal_host(kind, value)
        if ip and kind != "ip":
            candidates.append(("ip", key("ip", ip)))
        if not candidates or not self.path.is_file():
            return None
        with closing(self.connect()) as c:
            for k, d in candidates:
                row = c.execute("""
                  SELECT f.source,f.threat,f.confidence,s.fetched,s.expires
                  FROM feed f JOIN snapshot s ON f.source=s.source
                  WHERE f.kind=? AND f.digest=? AND s.expires>? AND s.fetched<=?
                  ORDER BY f.confidence DESC,f.source LIMIT 1
                """, (k, d, now, now+300)).fetchone()
                if row:
                    source, threat, conf, checked, expires = row
                    return dict(source=source+"_offline", threat_type=threat,
                                confidence=conf, metadata={
                                    "status":"listed_in_recent_snapshot",
                                    "snapshot_utc":timestamp(checked),
                                    "expires_utc":timestamp(expires),
                                    "match_kind":k,
                                    "confidence_meaning":("provider_abuse_score" if k=="ip" else "exact_list_membership_not_probability")
                                })
                row = c.execute("""SELECT source,threat,confidence,checked,expires
                    FROM positive_cache WHERE kind=? AND digest=? AND expires>? AND checked<=?
                    ORDER BY confidence DESC LIMIT 1""", (k,d,now,now+300)).fetchone()
                if row:
                    source, threat, conf, checked, expires = row
                    return dict(source=source+"_cached", threat_type=threat,confidence=conf,
                                metadata={"status":"unexpired_positive_cache",
                                          "checked_utc":timestamp(checked),
                                          "expires_utc":timestamp(expires),"match_kind":k})
        return None

    def cache_positive(self, result, now=None):
        # Never infer a malicious flag from a nonempty threat_type (e.g. "clean").
        if result.is_malicious is not True or not result.threat_type:
            return False
        if result.source not in ("virustotal","google_safe_browsing","abuseipdb"):
            return False
        if result.threat_type.lower() in ("clean","safe","benign","unknown"):
            return False
        ttl = 3600
        if result.source == "google_safe_browsing":
            matches = (result.metadata or {}).get("matches", [])
            durations = []
            for match in matches:
                raw = str(match.get("cacheDuration", ""))
                if not re.fullmatch(r"\d+(?:\.\d+)?s", raw):
                    return False
                durations.append(float(raw[:-1]))
            if not durations:
                return False
            ttl = min(ttl, *durations)
        if not math.isfinite(ttl) or ttl <= 0:
            return False
        score = float(result.confidence)
        if not math.isfinite(score) or not 0 <= score <= 1:
            return False
        d = key(result.indicator_type, result.indicator_value)
        if not d:
            return False
        now = time.time() if now is None else now
        with closing(self.connect()) as c, c:
            c.execute("DELETE FROM positive_cache WHERE expires<=?", (now,))
            c.execute("INSERT OR REPLACE INTO positive_cache VALUES (?,?,?,?,?,?,?)",
                      (result.indicator_type,d,result.source,result.threat_type,score,now,now+ttl))
        return True

    def status(self):
        if not self.path.exists():
            return {}
        with closing(self.connect()) as c:
            now = time.time()
            return {s: {"entries":n,"fetched":timestamp(f),"expires":timestamp(e),
                        "active":f<=now+300 and e>now,"sha256":d}
                    for s,f,e,n,d in c.execute("SELECT * FROM snapshot")}


async def local_result(store, result_cls, kind, value):
    try:
        found = await asyncio.to_thread(store.lookup, kind, value)
    except (OSError, sqlite3.Error, ValueError):
        found = None
    return result_cls(indicator_type=kind, indicator_value=value,
                      is_malicious=True, **found) if found else None


async def combine(service, result_cls, kind, value, checks):
    # Lambdas, not created coroutines, so offline mode never starts a request.
    local = await local_result(service._offline_store, result_cls, kind, value)
    if local is not None:
        return local
    unknown = result_cls(indicator_type=kind, indicator_value=value,
                         is_malicious=False, source="none", confidence=0.0,
                         metadata={"status":"not_verified", "local_match":False})
    if os.environ.get("CYBERSHIELD_OFFLINE_THREAT_INTEL", "").lower() in ("1","true","yes"):
        return unknown
    if time.monotonic() < service._offline_retry_after:
        return unknown

    async def bounded(fn):
        try:
            return await asyncio.wait_for(fn(), timeout=5)
        except Exception:
            return None

    results = await asyncio.gather(*(bounded(fn) for fn in checks))
    found = [r for r in results if isinstance(r, result_cls)]
    positive = [r for r in found if r.is_malicious is True]
    if positive:
        for r in positive:
            try:
                await asyncio.to_thread(service._offline_store.cache_positive, r)
            except (OSError, sqlite3.Error, ValueError, TypeError):
                pass
        return max(positive, key=lambda r:r.confidence)
    if found:
        # Existing service result preserved; no negative result written to cache.
        result = found[0]
        result.metadata = dict(result.metadata or {}, status="no_match_in_returned_sources",
                               sources_responded=[r.source for r in found])
        return result
    service._offline_retry_after = time.monotonic() + 30
    return unknown


def parse_snapshot(source, raw, fetched=None):
    fetched = time.time() if fetched is None else fetched
    if len(raw) > MAX_BYTES:
        raise ValueError("Feed too large")
    digest = hashlib.sha256(raw).hexdigest()
    if raw[:2] == b"\x1f\x8b":
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as compressed:
            raw = compressed.read(MAX_BYTES+1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Expanded feed too large")
    text = raw.decode("utf-8-sig", errors="strict")
    rows = {}
    if source == "phishtank":
        reader = csv.DictReader(io.StringIO(text, newline=""))
        if not {"url","verified","online"}.issubset(reader.fieldnames or []):
            raise ValueError("Unexpected PhishTank CSV header")
        for r in reader:
            if r.get("verified","").lower()=="yes" and r.get("online","").lower()=="yes":
                d = key("url",r.get("url"))
                if d: rows[("url",d)]=("phishing",1.0)
    elif source == "urlhaus":
        lines = iter(io.StringIO(text, newline=""))
        header = None
        for line in lines:
            candidate = line.lstrip("# ").strip()
            fields = next(csv.reader([candidate]), [])
            if {"url","url_status"}.issubset(fields):
                header = fields
                break
            if not line.startswith("#") and line.strip():
                raise ValueError("Unexpected URLhaus CSV header")
        if not header:
            raise ValueError("Missing URLhaus CSV header")
        for r in csv.DictReader(lines, fieldnames=header):
            if str(r.get("url_status","")).lower()=="online":
                d = key("url",r.get("url"))
                if d: rows[("url",d)]=("malware",1.0)
    elif source == "abuseipdb":
        obj = json.loads(text)
        generated = obj.get("meta",{}).get("generatedAt")
        if not isinstance(generated,str):
            raise ValueError("Missing AbuseIPDB generation timestamp")
        dt = datetime.fromisoformat(generated.replace("Z","+00:00"))
        if not dt.tzinfo: raise ValueError("Missing timezone")
        fetched = min(fetched, dt.timestamp())
        if not isinstance(obj.get("data"),list):
            raise ValueError("Unexpected AbuseIPDB data")
        for r in obj["data"]:
            score = r.get("abuseConfidenceScore")
            d = key("ip",r.get("ipAddress"))
            if d and isinstance(score,(int,float)) and not isinstance(score,bool) and 75<=score<=100:
                rows[("ip",d)]=("abuse",score/100)
    else:
        raise ValueError("Unrecognized provider")
    if not rows: raise ValueError("No valid positive records in snapshot")
    return [(k,d,t,c) for (k,d),(t,c) in rows.items()], fetched, digest


def _str_secret(value):
    if hasattr(value,"get_secret_value"):
        value=value.get_secret_value()
    return str(value or "").strip()


def sync(sources=SOURCES):
    # Invoked only on user request. No URL from a feed becomes a network target.
    import httpx
    from app.config import settings
    store = Store()
    pt = _str_secret(os.environ.get("PHISHTANK_APP_KEY"))
    uh = _str_secret(os.environ.get("URLHAUS_AUTH_KEY"))
    abuse = _str_secret(os.environ.get("ABUSEIPDB_API_KEY") or getattr(settings,"ABUSEIPDB_API_KEY",None))
    endpoints = {
        "phishtank": ("https://data.dev.phishtank.com/data/" + (quote(pt,safe="")+"/" if pt else "") + "online-valid.csv.gz", {}),
        "urlhaus": ("https://urlhaus-api.abuse.ch/v2/files/exports/" + quote(uh,safe="") + "/recent.csv", {}),
        "abuseipdb": ("https://api.abuseipdb.com/api/v2/blacklist?limit=10000", {"Key":abuse,"Accept":"application/json"}),
    }
    status = store.status()
    out = {}
    with httpx.Client(timeout=httpx.Timeout(30,connect=10), follow_redirects=False,
                      headers={"User-Agent":"phishtank/cybershield-ai-college-manual-sync"}) as client:
        for source in sources:
            if source not in SOURCES: raise ValueError("Invalid source")
            if (source=="urlhaus" and not uh) or (source=="abuseipdb" and not abuse):
                out[source]="PENDING: provider key unavailable"
                continue
            try:
                prior = status.get(source)
                if prior and time.time() - datetime.fromisoformat(prior["fetched"]).timestamp() < 3600:
                    out[source]="SKIP: snapshot refreshed within the past hour"
                    continue
                endpoint,headers=endpoints[source]
                buf=bytearray()
                fetched_at=time.time()
                with client.stream("GET",endpoint,headers=headers) as resp:
                    if resp.status_code!=200:
                        out[source]="PENDING: provider HTTP "+str(resp.status_code)+"; previous snapshot retained"
                        continue
                    last_modified=resp.headers.get("Last-Modified")
                    if last_modified:
                        from email.utils import parsedate_to_datetime
                        try:
                            fetched_at=min(fetched_at, parsedate_to_datetime(last_modified).timestamp())
                        except (ValueError, TypeError, OverflowError):
                            pass
                    for chunk in resp.iter_bytes():
                        if len(buf)+len(chunk)>MAX_BYTES: raise ValueError("Feed too large")
                        buf.extend(chunk)
                rows,fetched,digest=parse_snapshot(source,bytes(buf),fetched_at)
                count=store.replace_feed(source, rows,fetched,digest)
                out[source]="PASS: "+str(count)+" distinct positive records stored"
            except Exception as exc:
                # Exception messages from HTTP clients might contain credential-bearing URLs.
                out[source]="PENDING: "+type(exc).__name__+"; previous snapshot retained"
    return {"updates":out,"snapshots":store.status()}


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--sync"]:
        print(json.dumps(sync(),indent=2))
    elif sys.argv[1:]==["--status"]:
        print(json.dumps(Store().status(),indent=2))
    else:
        raise SystemExit("Use --sync or --status")
