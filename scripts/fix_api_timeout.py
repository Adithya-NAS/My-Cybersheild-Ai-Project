from pathlib import Path
from datetime import datetime
import shutil

root = Path(r"D:\my-app")
path = root / "frontend/src/services/api.ts"
original = path.read_text(encoding="utf-8-sig")
text = original

methods = ["scanText", "scanUrl", "scanQr", "scanQrData"]

for method in methods:
    start = text.index("  async " + method + "(")
    end = text.index("\n  }", start)
    block = text[start:end]

    if block.count("    });") != 1:
        raise RuntimeError("Source mismatch: " + method)

    updated = block.replace(
        "    });",
        "    }, 60000);",
        1
    )

    text = text[:start] + updated + text[end:]
    print("TIMEOUT UPDATED:", method, "60 seconds")

old = "      if (error instanceof ApiError) throw error;"

new = """      if (error instanceof ApiError) throw error;

      if (error instanceof Error && error.name === 'AbortError') {
        throw new ApiError(
          `Request timed out after ${timeoutMs / 1000} seconds. Please check the backend and try again.`,
          0,
          error,
        );
      }"""

if text.count(old) != 1:
    raise RuntimeError("Error handler source mismatch")

text = text.replace(old, new, 1)

backup = root / "backups" / (
    "api_timeout_" + datetime.now().strftime("%Y%m%d_%H%M%S")
) / "api.ts"

backup.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(path, backup)

assert path.read_bytes() == backup.read_bytes()
print("BACKUP VERIFIED:", backup)

try:
    path.write_text(text, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == text
except Exception:
    shutil.copy2(backup, path)
    raise

print("=" * 50)
print("API TIMEOUT PATCH: PASS")
print("Image timeout: UNCHANGED")
print("Dashboard and Analytics: UNCHANGED")
print("Backend, models and datasets: UNCHANGED")
print("Runtime verification: PENDING")
print("=" * 50)
