"""Bounded subprocess bridge to the verified isolated image environment."""
import asyncio
import json
import math
import os
import subprocess
import threading
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_PY = _ROOT / ".venv_image/Scripts/python.exe"
_WORKER = Path(__file__).with_name("image_fusion_worker.py")
_LOCK = threading.BoundedSemaphore(1)
_LAST_STATUS = "not_checked_in_server_process"
THRESHOLD = 0.4254953337349451

def health():
    available = _PY.is_file() and _PY.stat().st_size > 0 and _WORKER.is_file()
    return {"candidate": "EfficientNet-B0 + OCR + Logistic Regression",
            "runtime_files_present": available, "last_status": _LAST_STATUS,
            "last_inference_ok": available and _LAST_STATUS == "ok",
            "production_approved": False, "quality_gate_passed": False,
            "threshold": THRESHOLD}

def _infer(content):
    global _LAST_STATUS
    if not 0 < len(content) <= 20*1024*1024:
        return {"status":"invalid_image","reason":"Invalid image size"}
    if not _LOCK.acquire(blocking=False):
        return {"status":"unavailable","reason":"Image scanner busy; retry later"}
    try:
        if not _PY.is_file() or _PY.stat().st_size == 0:
            raise RuntimeError("Missing image runtime")
        proc=subprocess.run([str(_PY),"-I",str(_WORKER)],input=content,
                            capture_output=True,timeout=120,cwd=str(_ROOT),
                            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        if len(proc.stdout)>2_000_000:
            raise ValueError("Worker response too large")
        out=json.loads(proc.stdout.decode("utf-8"))
        if out.get("status")=="invalid_image" and proc.returncode==0:
            return {"status":"invalid_image","reason":"Invalid or unsupported image"}
        if proc.returncode!=0 or out.get("status")!="ok":
            raise RuntimeError("Worker unavailable")
        p,q=out["phishing"],out["legitimate"]
        if not all(isinstance(n,(int,float)) and math.isfinite(n) and 0<=n<=1 for n in (p,q)) or abs(p+q-1)>1e-5:
            raise ValueError("Invalid probability response")
        if out["prediction"]!=("phishing" if p>=THRESHOLD else "legitimate"):
            raise ValueError("Unexpected prediction")
        if not isinstance(out.get("ocr_text"),str) or out.get("ocr_status") not in ("success","empty"):
            raise ValueError("Invalid OCR response")
        _LAST_STATUS="ok"
        return out
    except Exception:
        _LAST_STATUS="unavailable"
        return {"status":"unavailable","reason":"Frozen image analysis unavailable"}
    finally:
        _LOCK.release()

async def classify_image(content):
    return await asyncio.to_thread(_infer,content)
