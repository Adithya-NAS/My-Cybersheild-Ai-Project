
import ast
from pathlib import Path

path = Path(
    r"D:\my-app\staging_integration\ml_models.py"
)

code = path.read_text(encoding="utf-8")

start = code.index(
    '                        old = b"base_scoreSL'
)

end = code.index(
    "                    return bytes(raw)", start
)

replacement = r'''                        marker = b"base_scoreSL"
                        pos = raw.find(marker)

                        if pos >= 0:
                            offset = pos + len(marker)
                            length = int.from_bytes(
                                raw[offset:offset + 8], "big"
                            )
                            begin = offset + 8
                            finish = begin + length
                            value = bytes(raw[begin:finish])

                            if value.startswith(b"[") and value.endswith(b"]"):
                                scalar = value[1:-1]
                                float(scalar)

                                raw[offset:finish] = (
                                    len(scalar).to_bytes(8, "big")
                                    + scalar
                                )
'''

code = code[:start] + replacement + code[end:]

# Validate syntax before writing.
ast.parse(code)

path.write_text(code, encoding="utf-8")

print("Dynamic SHAP compatibility patch: PASS")
print("Syntax check: PASS")
print("Production files: UNCHANGED")
print("Runtime verification: PENDING")
