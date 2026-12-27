from pathlib import Path
from datetime import datetime
import ast
import shutil

root = Path(r"D:\my-app")

api = root / "backend/app/api/scan.py"
model = root / "staging_integration/ml_models.py"
schema = root / "backend/app/schemas/scan.py"

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup = root / "backups" / f"qr_api_fix_{stamp}"

originals = {
    api: api.read_text(encoding="utf-8"),
    model: model.read_text(encoding="utf-8"),
    schema: schema.read_text(encoding="utf-8"),
}

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected source: {old[:100]}")
    return text.replace(old, new, 1)

# 1. Remove artificial fallback probabilities
m = originals[model]

m = replace_once(
    m,
    'probabilities={"benign": 0.4, "malicious": 0.3, "tampered": 0.3}',
    'probabilities={}'
)

# 2. Add QR-specific model fields to schema
s = originals[schema]

fields = '''
    qr_model_confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    qr_model_probabilities: Optional[Dict[str, float]] = None
    qr_model_verdict: Optional[str] = None
'''

s = replace_once(
    s,
    "\n\nclass ScanResultBase(BaseModel):",
    fields + "\n\nclass ScanResultBase(BaseModel):"
)

s = replace_once(
    s,
    "\n\nclass ScanResult(ScanResultBase):",
    fields + '''
    primary_qr_index: Optional[int] = None

class ScanResult(ScanResultBase):'''
)

# 3. Correct QR endpoint
a = originals[api]

start = a.index("async def scan_qr(")
end = a.index("    return result", start) + len("    return result")

q = a[start:end]

q = replace_once(
    q,
    '            "risk_score": qr_url_risk,',
    '''            "risk_score": qr_url_risk,
            "qr_model_result": qr_model_result,'''
)

# Preserve existing risk checks and flag unavailable model
q = replace_once(
    q,
    '        qr_info["risk_score"] = qr_risk',
    '''        model_result = qr_info["qr_model_result"]
        if model_result is None or not model_result.probabilities:
            qr_risk = max(qr_risk, 0.5)

        qr_info["risk_score"] = qr_risk'''
)

q = replace_once(
    q,
    "    overall_confidence = 0.4",
    "    overall_confidence = 0.0"
)

q = replace_once(
    q,
    "    overall_confidence = 0.6 if overall_risk_score > 0.3 else 0.4",
    '''    primary_qr = max(
        all_qr_indicators,
        key=lambda item: item["risk_score"]
    )

    primary_model = primary_qr["qr_model_result"]

    model_available = bool(
        primary_model is not None
        and primary_model.probabilities
    )

    qr_probabilities = (
        primary_model.probabilities
        if model_available else None
    )

    overall_confidence = (
        primary_model.confidence
        if model_available else 0.0
    )'''
)

q = replace_once(
    q,
    '            "explanation": qr_info.get("explanation"),',
    '''            "explanation": qr_info.get("explanation"),
            "qr_model_confidence": (
                qr_info["qr_model_result"].confidence
                if qr_info["qr_model_result"]
                and qr_info["qr_model_result"].probabilities
                else None
            ),
            "qr_model_probabilities": (
                qr_info["qr_model_result"].probabilities
                if qr_info["qr_model_result"]
                and qr_info["qr_model_result"].probabilities
                else None
            ),
            "qr_model_verdict": (
                qr_info["qr_model_result"].verdict
                if qr_info["qr_model_result"]
                and qr_info["qr_model_result"].probabilities
                else None
            ),'''
)

q = replace_once(
    q,
    "    primary_explanation = all_qr_explanations[0] if all_qr_explanations else None",
    '    primary_explanation = primary_qr.get("explanation")'
)

q = replace_once(
    q,
    "        confidence=overall_confidence,",
    '''        confidence=overall_confidence,
        probabilities=qr_probabilities,
        qr_model_confidence=(
            overall_confidence if model_available else None
        ),
        qr_model_probabilities=qr_probabilities,
        qr_model_verdict=(
            primary_model.verdict if model_available else None
        ),
        primary_qr_index=primary_qr["qr_index"],'''
)

a = a[:start] + q + a[end:]

# 4. Correct unsupported malicious URL warning
a = replace_once(
    a,
    "The links in this message lead to known malicious sites",
    "Links in this message may be unsafe. Verify the destination independently."
)

updates = {
    api: a,
    model: m,
    schema: s,
}

# 5. Validate before writing
for path, content in updates.items():
    ast.parse(content)
    compile(content, str(path), "exec")
    print("SYNTAX PASS:", path.name)

# 6. Backup all affected files
for path in updates:
    destination = backup / path.relative_to(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, destination)
    assert path.read_bytes() == destination.read_bytes()

print("BACKUP VERIFIED:", backup)

# 7. Apply changes with rollback on failure
try:
    for path, content in updates.items():
        path.write_text(content, encoding="utf-8")

    for path, content in updates.items():
        assert path.read_text(encoding="utf-8") == content
        print("PATCH VERIFIED:", path)

except Exception:
    for path in updates:
        shutil.copy2(backup / path.relative_to(root), path)
    raise

print("\nQR API PATCH: PASS")
print("Model weights unchanged")
print("Datasets unchanged")
print("Runtime testing required")