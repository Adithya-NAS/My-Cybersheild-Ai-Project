from pathlib import Path
from datetime import datetime
import ast
import shutil

p = Path("staging_integration/ml_models.py")
source = p.read_text(encoding="utf-8-sig")
lines = source.splitlines(keepends=True)
tree = ast.parse(source)

backup = Path("backups") / (
    "phase8_fix_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)
backup.mkdir(parents=True, exist_ok=False)
shutil.copy2(p, backup / p.name)

targets = {
    "_fallback_text_result": "TextClassificationResult",
    "_fallback_url_result": "URLClassificationResult",
    "_fallback_qr_result": "QRClassificationResult",
}

edits = []

for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name in targets:
        result = targets[node.name]
        body = f'''        return {result}(
            verdict="suspicious",
            risk_score=0.5,
            confidence=0.0,
            probabilities={{}},
            indicators=[{{
                "type": "model_unavailable",
                "description": "Classification unavailable. Safety not verified.",
                "severity": "medium",
                "matched_value": None,
            }}],
        )
'''
        edits.append(
            (node.body[0].lineno - 1, node.end_lineno, body)
        )

if len(edits) != 3:
    raise RuntimeError("Expected three fallback methods")

for start, end, body in sorted(edits, reverse=True):
    lines[start:end] = [body]

updated = "".join(lines)
compile(updated, str(p), "exec")
p.write_text(updated, encoding="utf-8")

print("FALLBACK PATCH: PASS")
print("SYNTAX CHECK: PASS")
print("BACKUP:", backup)
print("MODEL FILES CHANGED: NO")
print("DATASETS CHANGED: NO")
print("PRODUCTION CHANGED: NO")
