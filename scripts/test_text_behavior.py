
import sys
import importlib.util
from pathlib import Path

BASE = Path(r"D:\my-app")
sys.path.insert(0, str(BASE / "backend"))

spec = importlib.util.spec_from_file_location(
    "staging_ml_models",
    BASE / "staging_integration/ml_models.py"
)

module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

manager = module.MLModelManager()
manager.load_models()

samples = {
    "safe": [
        "Good morning, how are you?",
        "Hello, we have a class tomorrow.",
        "Please bring your notebook tomorrow.",
        "I will call you in the evening.",
        "Happy birthday my friend.",
        "The meeting starts at 10 AM.",
        "Please submit your college assignment.",
        "Thank you for your help.",
        "I reached home safely.",
        "Can we meet tomorrow?"
    ],
    "high_risk": [
        "Your bank account is blocked. Verify your password now.",
        "Share your OTP to receive your refund.",
        "You won a lottery. Pay a processing fee.",
        "Send your ATM PIN to unlock your account.",
        "Your account will expire. Enter your login credentials."
    ]
}

for expected, messages in samples.items():
    passed = 0

    print("\nEXPECTED:", expected)

    for message in messages:
        result = manager._classify_text_sync(
            message, "auto"
        )

        ok = result.verdict == expected
        passed += int(ok)

        print(
            "PASS" if ok else "FAIL",
            "|", result.verdict,
            "|", round(result.confidence * 100, 2),
            "|", message
        )

        if not ok:
            print("Probabilities:", result.probabilities)

    print("GROUP RESULT:", passed, "/", len(messages))

manager._executor.shutdown(wait=True)

print("\nProduction files unchanged.")
