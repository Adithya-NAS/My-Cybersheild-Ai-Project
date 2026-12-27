import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(r"D:\my-app")
TARGET = ROOT / "staging_integration/ml_models.py"
BACKUP = ROOT / "staging_integration/ml_models_pre_phase7_15.py.bak"
MODEL = ROOT / "models/candidates/phase7_15_resumed_20261225_085958"

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

require(TARGET.read_bytes() == BACKUP.read_bytes(),
        "Backup mismatch or patch already applied")

required = [
    "text_classifier.pkl",
    "word_vectorizer.pkl",
    "char_vectorizer.pkl",
    "label_map.pkl",
    "selected_validation.json",
]

for name in required:
    require((MODEL / name).is_file(), f"Missing: {name}")

config = json.loads(
    (MODEL / "selected_validation.json").read_text()
)

require(config["decision_weights"] == [1, 8, 2, 1],
        "Unexpected decision weights")

source = TARGET.read_text(encoding="utf-8")

def replace(old, new, count=1):
    global source
    require(source.count(old) == count,
            f"Unexpected source structure: {old[:80]}")
    source = source.replace(old, new)

replace(
    "self._text_vectorizer = None\n        self._url_vectorizer",
    "self._text_vectorizer = None\n"
    "        self._text_char_vectorizer = None\n"
    "        self._url_vectorizer"
)

replace(
    "return self._text_model is not None and self._text_vectorizer is not None",
    "return (self._text_model is not None\n"
    "                and self._text_vectorizer is not None\n"
    "                and self._text_char_vectorizer is not None)"
)

replace(
    'models/candidates/phase7_2/text_classifier.pkl',
    'models/candidates/phase7_15_resumed_20261225_085958/text_classifier.pkl'
)

replace(
    'vectorizer_path = model_path.with_name("text_vectorizer.pkl")',
    'vectorizer_path = model_path.with_name("word_vectorizer.pkl")'
)

replace(
    "self._text_vectorizer = joblib.load(vectorizer_path)",
    "self._text_vectorizer = joblib.load(vectorizer_path)\n"
    "                self._text_char_vectorizer = joblib.load(\n"
    '                    model_path.with_name("char_vectorizer.pkl")\n'
    "                )"
)

replace(
    "or self._text_model.n_features_in_ != 5000\n"
    "                or len(self._text_vectorizer.vocabulary_) != 5000",
    "or self._text_model.n_features_in_ != 50000\n"
    "                or len(self._text_vectorizer.vocabulary_) != 20000\n"
    "                or len(self._text_char_vectorizer.vocabulary_) != 30000"
)

replace(
    'self._metadata["text_classifier"].version = "7.2.0"',
    'self._metadata["text_classifier"].version = "7.15.0"'
)

replace(
    "self._text_vectorizer = None\n            self._text_explainer = None",
    "self._text_vectorizer = None\n"
    "            self._text_char_vectorizer = None\n"
    "            self._metadata.pop('text_classifier', None)\n"
    "            self._text_explainer = None"
)

replace(
    "n_features = len(self._text_vectorizer.vocabulary_)",
    "n_features = self._text_model.n_features_in_"
)

replace(
    "if not self._text_model or not self._text_vectorizer:",
    "if not self.text_model_ready:",
    count=2
)

helper = '''    def _build_text_features(self, processed_text):
        word = self._text_vectorizer.transform([processed_text])
        char = self._text_char_vectorizer.transform([processed_text])
        X = hstack([word, char], format="csr", dtype=np.float32)

        if X.shape != (1, 50000):
            raise ValueError("Text feature shape mismatch")

        return X

    def _select_text_class(self, probabilities):
        weights = np.array([1.0, 8.0, 2.0, 1.0])
        return int(np.argmax(probabilities * weights))

'''

replace(
    "    def _preprocess_text(",
    helper + "    def _preprocess_text("
)

replace(
    "X = self._text_vectorizer.transform([processed_text])",
    "X = self._build_text_features(processed_text)",
    count=2
)

old_prediction = '''            thresholds = {0: 0.1, 1: 0.9, 2: 0.1, 3: 0.9}
            predicted_class_idx = int(np.argmax(probabilities))
            for idx in np.argsort(probabilities)[::-1]:
                cls = int(self._text_model.classes_[idx])
                if probabilities[idx] >= thresholds[cls]:
                    predicted_class_idx = int(idx)
                    break'''

replace(
    old_prediction,
    "            predicted_class_idx = self._select_text_class(probabilities)",
    count=2
)

replace(
    "feature_names = self._text_vectorizer.get_feature_names_out()",
    "feature_names = np.concatenate([\n"
    '                        ["word:" + f for f in self._text_vectorizer.get_feature_names_out()],\n'
    '                        ["char:" + f for f in self._text_char_vectorizer.get_feature_names_out()]\n'
    "                    ])"
)

# Validate syntax before writing.
ast.parse(source)
compile(source, str(TARGET), "exec")

# Verify that non-text methods remain unchanged.
old_tree = ast.parse(BACKUP.read_text(encoding="utf-8"))
new_tree = ast.parse(source)

def protected_methods(tree):
    return {
        node.name: ast.dump(node, include_attributes=False)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and ("url" in node.name or "qr" in node.name)
    }

require(
    protected_methods(old_tree) == protected_methods(new_tree),
    "Unexpected URL or QR code modification"
)

# Write only after all checks pass.
temp = TARGET.with_suffix(".tmp")
temp.write_text(source, encoding="utf-8")
temp.replace(TARGET)

print("BACKUP INTEGRITY: PASS")
print("MODEL ARTIFACT CHECK: PASS")
print("DECISION WEIGHTS: PASS")
print("PYTHON SYNTAX: PASS")
print("URL AND QR METHODS UNCHANGED: PASS")
print("TEXT VERSION: 7.15.0")
print("TEXT FEATURES: 50000")
print("STAGING PATCH: SUCCESS")
print("RUNTIME VERIFICATION: PENDING")
print("PRODUCTION FILES: NOT MODIFIED")
