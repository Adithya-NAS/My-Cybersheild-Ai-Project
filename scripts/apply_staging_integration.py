
import ast
from pathlib import Path

BASE = Path(r"D:\my-app")
STAGE = BASE / "staging_integration"
SOURCE = BASE / "backend/app/core/ml_models.py"
TARGET = STAGE / "ml_models.py"

source = SOURCE.read_text(encoding="utf-8")
code = TARGET.read_text(encoding="utf-8")

if code != source:
    raise RuntimeError("Staging copy differs from original")

def replace(old, new, count=1):
    global code
    if code.count(old) != count:
        raise RuntimeError(f"Unexpected match count: {old[:80]}")
    code = code.replace(old, new)

replace(
    "import asyncio",
    """import asyncio
import re
import sys
from scipy.sparse import csr_matrix, hstack"""
)

replace(
    "from app.config import settings",
    """from app.config import settings

_PROJECT = Path(r"D:\\my-app")
sys.path.insert(0, str(_PROJECT / "scripts"))

from phase7_11_url_domain_ngram_maxdf import (
    STRUCTURAL_FEATURE_ORDER,
    extract_structural_features,
    build_structural_matrix,
    _extract_domain,
)"""
)

replace(
    "model_path = settings.TEXT_MODEL_PATH",
    """model_path = _PROJECT / "models/candidates/phase7_2/text_classifier.pkl" """
)

replace(
    "model_path = settings.URL_MODEL_PATH",
    """model_path = _PROJECT / "models/candidates/phase7_14/url/url_classifier.pkl" """
)

replace(
    "text = text.lower().strip()",
    'text = re.sub(r"\\s+", " ", text.lower().strip())'
)

# Both classification and explanation use the same thresholds.
replace(
    "predicted_class_idx = int(np.argmax(probabilities))\n"
    "            predicted_class_numeric = self._text_model.classes_[predicted_class_idx]",
    """thresholds = {0: 0.1, 1: 0.9, 2: 0.1, 3: 0.9}
            predicted_class_idx = int(np.argmax(probabilities))
            for idx in np.argsort(probabilities)[::-1]:
                cls = int(self._text_model.classes_[idx])
                if probabilities[idx] >= thresholds[cls]:
                    predicted_class_idx = int(idx)
                    break
            predicted_class_numeric = self._text_model.classes_[predicted_class_idx]""",
    count=2
)

replace(
    "self._url_model = joblib.load(model_path)",
    """self._url_model = joblib.load(model_path)
            self._url_full_vectorizer = joblib.load(
                model_path.parent / "char_vectorizer.pkl"
            )
            self._url_domain_vectorizer = joblib.load(
                model_path.parent / "domain_vectorizer.pkl"
            )"""
)

replace(
    "self._init_url_explainer()",
    """expected = (
                list(STRUCTURAL_FEATURE_ORDER)
                + ["char_ngram:" + g for g in
                   self._url_full_vectorizer.get_feature_names_out()]
                + ["domain_ngram:" + g for g in
                   self._url_domain_vectorizer.get_feature_names_out()]
            )
            if (
                list(self._url_feature_names) != expected
                or len(expected) != 8043
                or self._url_model.n_features_in_ != 8043
                or self._url_threshold != 0.68
                or list(self._url_model.classes_) != [0, 1]
            ):
                raise ValueError("URL candidate compatibility failed")

            self._url_label_map = {"safe": 0, "phishing": 1}
            self._metadata["url_classifier"].classes = ["safe", "phishing"]
            self._metadata["url_classifier"].version = "7.14.0"
            self._init_url_explainer()"""
)

replace(
    "self._init_text_explainer()",
    """if (
                list(self._text_model.classes_) != [0, 1, 2, 3]
                or self._text_label_map != {
                    "safe": 0, "spam": 1,
                    "phishing": 2, "scam": 3
                }
                or self._text_model.n_features_in_ != 5000
                or len(self._text_vectorizer.vocabulary_) != 5000
            ):
                raise ValueError("Text candidate compatibility failed")

            self._metadata["text_classifier"].version = "7.2.0"
            self._init_text_explainer()"""
)

replace(
    "features: Dict[str, Any],\n    ) -> Tuple[np.ndarray,",
    "features: Dict[str, Any],\n        url: str,\n    ) -> Tuple[np.ndarray,"
)

start = code.index(
    "        # Build feature vector matching training order",
    code.index("    def _predict_url(")
)

end = code.index(
    "        probabilities = self._url_model.predict_proba(X)[0]",
    start
)

code = code[:start] + """        structural = build_structural_matrix([url])
        full = self._url_full_vectorizer.transform([url])
        domain = self._url_domain_vectorizer.transform(
            [_extract_domain(url)]
        )
        X = hstack([
            csr_matrix(structural), full, domain
        ]).tocsr()

        if X.shape != (1, 8043):
            raise ValueError("URL feature shape mismatch")

        feature_vector = X.toarray()[0].tolist()

""" + code[end:]

replace(
    "self._predict_url(features)",
    "self._predict_url(features, url)",
    count=2
)

# Keep rule-based indicators independent from ML features.
# QR and Image-related methods are not replaced.

ast.parse(code)

TARGET.write_text(code, encoding="utf-8")

print("STAGING PATCH: PASS")
print("SYNTAX CHECK: PASS")
print("Text candidate: Phase 7.2")
print("URL candidate: Phase 7.14")
print("Production files: UNCHANGED")
print("Runtime verification: PENDING")
print("Staging file:", TARGET)
