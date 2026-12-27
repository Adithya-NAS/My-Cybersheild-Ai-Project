"""
ML Model Manager - Singleton for loading and managing all ML models.

Loads models at startup and provides async inference methods.
Thread-safe for concurrent requests.
"""
import asyncio
import re
import sys
from scipy.sparse import csr_matrix, hstack
import hashlib
import joblib
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import structlog
from pydantic import BaseModel

# XGBoost for QR model (native .xgb format, NOT joblib)
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    xgb = None
    XGB_AVAILABLE = False

from app.config import settings

_PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_PROJECT / "scripts"))

from phase7_11_url_domain_ngram_maxdf import (
    STRUCTURAL_FEATURE_ORDER,
    extract_structural_features,
    build_structural_matrix,
    _extract_domain,
)

# SHAP for explainability - optional import with graceful degradation
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False

logger = structlog.get_logger(__name__)


class ModelMetadata(BaseModel):
    """Metadata for a loaded model."""

    name: str
    version: str
    model_type: str
    classes: List[str]
    feature_names: Optional[List[str]] = None
    loaded_at: float
    file_hash: str


class QRClassificationResult(BaseModel):
    """QR code classification result."""

    verdict: str
    risk_score: float
    confidence: float
    probabilities: Dict[str, float]
    indicators: List[Dict[str, Any]]


class TextClassificationResult(BaseModel):
    """Text classification result."""

    verdict: str
    risk_score: float
    confidence: float
    probabilities: Dict[str, float]
    indicators: List[Dict[str, Any]]


class URLClassificationResult(BaseModel):
    """URL classification result."""

    verdict: str
    risk_score: float
    confidence: float
    probabilities: Dict[str, float]
    indicators: List[Dict[str, Any]]


class MLModelManager:
    """
    Singleton manager for all ML models.

    Handles:
    - Lazy loading of models
    - Thread-safe inference via thread pool
    - Model metadata tracking
    - Graceful degradation if models missing
    """

    _instance: Optional["MLModelManager"] = None
    _initialized: bool = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._text_model = None
        self._url_model = None
        self._qr_model = None
        self._text_vectorizer = None
        self._text_char_vectorizer = None
        self._url_vectorizer = None
        self._qr_vectorizer = None
        self._url_feature_names: Optional[List[str]] = None
        self._qr_struct_feature_names: Optional[List[str]] = None
        self._text_label_map: Optional[Dict[int, str]] = None
        self._url_label_map: Optional[Dict[int, str]] = None
        self._qr_label_map: Optional[Dict[str, int]] = None
        self._url_threshold: Optional[float] = None
        self._qr_threshold: Optional[float] = None
        self._executor = ThreadPoolExecutor(max_workers=4)
        self._metadata: Dict[str, ModelMetadata] = {}
        self._initialized = True

        logger.info("ml_model_manager_initialized")

    @property
    def text_model_ready(self) -> bool:
        """Check if Text model AND its required vectorizer are loaded."""
        return (self._text_model is not None
                and self._text_vectorizer is not None
                and self._text_char_vectorizer is not None)

    @property
    def url_model_ready(self) -> bool:
        """Check if URL model AND its required feature names are loaded."""
        return self._url_model is not None and self._url_feature_names is not None

    @property
    def qr_model_ready(self) -> bool:
        """Check if QR model AND its required artifacts are loaded."""
        return (
            self._qr_model is not None
            and self._qr_vectorizer is not None
            and self._qr_struct_feature_names is not None
            and self._qr_label_map is not None
        )

    @property
    def is_ready(self) -> bool:
        """Check if ALL models are fully ready for inference."""
        return self.text_model_ready and self.url_model_ready and self.qr_model_ready

    def load_models(self) -> None:
        """Load all models from disk. Called at startup."""
        logger.info("loading_ml_models")

        # Load text classifier
        self._load_text_model()

        # Load URL classifier
        self._load_url_model()


        # Load QR classifier (Phase 3 candidate)
        self._load_qr_model()
        loaded = []
        if self._text_model:
            loaded.append("text_classifier")
        if self._url_model:
            loaded.append("url_classifier")
        if self._qr_model:
            loaded.append("qr_classifier")

        logger.info("ml_models_loaded", loaded=loaded, count=len(loaded))

    def _load_text_model(self) -> None:
        """Load text classification model and vectorizer."""
        model_path = _PROJECT / "models/candidates/phase7_15_resumed_20261225_085958/text_classifier.pkl" 
        vectorizer_path = model_path.with_name("word_vectorizer.pkl")

        if not model_path.exists():
            logger.warning("text_model_not_found", path=str(model_path))
            return

        try:
            # Load model
            self._text_model = joblib.load(model_path)

            # Load label map first (needed to convert numeric classes back to string labels)
            label_map_path = model_path.parent / "text_label_map.pkl"
            if not label_map_path.exists():
                # Backward-compatible fallback to a shared label_map.pkl
                label_map_path = model_path.parent / "label_map.pkl"
            if label_map_path.exists():
                self._text_label_map = joblib.load(label_map_path)
                logger.info("text_label_map_loaded", path=str(label_map_path))

            # Load vectorizer if exists
            if vectorizer_path.exists():
                self._text_vectorizer = joblib.load(vectorizer_path)
                self._text_char_vectorizer = joblib.load(
                    model_path.with_name("char_vectorizer.pkl")
                )
            else:
                logger.warning("text_vectorizer_not_found", path=str(vectorizer_path))
                self._text_vectorizer = None

            # Compute file hash for versioning
            file_hash = self._compute_file_hash(model_path)

            # Extract metadata (classes must be strings for Pydantic validation)
            classes_raw = getattr(self._text_model, "classes_", ["safe", "suspicious", "high_risk"]).tolist()
            if self._text_label_map is not None:
                reverse_map = {v: k for k, v in self._text_label_map.items()}
                classes = [reverse_map.get(int(c), str(c)) for c in classes_raw]
            else:
                classes = [str(c) for c in classes_raw]

            self._metadata["text_classifier"] = ModelMetadata(
                name="text_classifier",
                version="1.0.0",
                model_type=type(self._text_model).__name__,
                classes=classes,
                loaded_at=time.time(),
                file_hash=file_hash,
            )

            # Initialize SHAP explainer for text model
            if (
                list(self._text_model.classes_) != [0, 1, 2, 3]
                or self._text_label_map != {
                    "safe": 0, "spam": 1,
                    "phishing": 2, "scam": 3
                }
                or self._text_model.n_features_in_ != 50000
                or len(self._text_vectorizer.vocabulary_) != 20000
                or len(self._text_char_vectorizer.vocabulary_) != 30000
            ):
                raise ValueError("Text candidate compatibility failed")

            self._metadata["text_classifier"].version = "7.15.0"
            self._init_text_explainer()

            logger.info("text_model_loaded", path=str(model_path), classes=classes)

        except Exception as e:
            logger.error("text_model_load_failed", path=str(model_path), error=str(e))
            self._text_model = None
            self._text_vectorizer = None
            self._text_char_vectorizer = None
            self._metadata.pop('text_classifier', None)
            self._text_explainer = None

    def _init_text_explainer(self) -> None:
        """Initialize SHAP LinearExplainer for text model."""
        self._text_explainer = None
        if not SHAP_AVAILABLE:
            logger.info("shap_not_available_text_explainer_skipped")
            return
        if self._text_model is None or self._text_vectorizer is None:
            logger.info("text_model_or_vectorizer_missing_explainer_skipped")
            return
        try:
            import scipy.sparse as sp
            # Create a sparse background dataset for LinearExplainer
            n_features = self._text_model.n_features_in_
            background = sp.csr_matrix(np.zeros((1, n_features)))
            self._text_explainer = shap.LinearExplainer(self._text_model, background, feature_perturbation="interventional")
            logger.info("text_shap_explainer_initialized", n_features=n_features)
        except Exception as e:
            logger.warning("text_shap_explainer_init_failed", error=str(e))
            self._text_explainer = None

    def _load_url_model(self) -> None:
        """Load URL classification model and vectorizer."""
        model_path = _PROJECT / "models/candidates/phase7_14/url/url_classifier.pkl" 
        vectorizer_path = model_path.with_name("url_vectorizer.pkl")

        if not model_path.exists():
            logger.warning("url_model_not_found", path=str(model_path))
            return

        try:
            self._url_model = joblib.load(model_path)
            self._url_full_vectorizer = joblib.load(
                model_path.parent / "char_vectorizer.pkl"
            )
            self._url_domain_vectorizer = joblib.load(
                model_path.parent / "domain_vectorizer.pkl"
            )

            # Load label map for numeric-to-string class conversion (URL-specific)
            label_map_path = model_path.parent / "url_label_map.pkl"
            if not label_map_path.exists():
                # Backward-compatible fallback to a shared label_map.pkl
                label_map_path = model_path.parent / "label_map.pkl"
            if label_map_path.exists():
                self._url_label_map = joblib.load(label_map_path)
                logger.info("url_label_map_loaded", path=str(label_map_path))

            # Load vectorizer if exists (may be None for feature-based models)
            if vectorizer_path.exists():
                self._url_vectorizer = joblib.load(vectorizer_path)
            else:
                logger.warning("url_vectorizer_not_found", path=str(vectorizer_path))
                self._url_vectorizer = None

            # Load feature names if available (for feature-based URL models)
            feature_names_path = model_path.parent / "url_feature_names.pkl"
            if feature_names_path.exists():
                self._url_feature_names = joblib.load(feature_names_path)
                logger.info("url_feature_names_loaded", path=str(feature_names_path), count=len(self._url_feature_names))
            else:
                self._url_feature_names = None

            # Load domain lookup for domain-based features (from phase7_4 training)
            domain_lookup_path = model_path.parent / "domain_lookup.pkl"
            if domain_lookup_path.exists():
                self._domain_lookup = joblib.load(domain_lookup_path)
                logger.info("domain_lookup_loaded", path=str(domain_lookup_path))
                # NOTE: The Bayesian prior fallback for unseen domains was rolled
                # back after validation-set evaluation showed it cannot meet
                # acceptance criteria (macro-F1 >= 0.80 and phishing recall >=
                # 0.90 at any threshold). Unseen domains now fall back to
                # all-zero domain features (safe_count=0, phish_count=0).
            else:
                self._domain_lookup = None
                logger.debug("domain_lookup_not_found", path=str(domain_lookup_path))

            # Load selected threshold for URL classifier (from phase7_4 training)
            threshold_path = model_path.parent / "selected_threshold.txt"
            if threshold_path.exists():
                try:
                    self._url_threshold = float(threshold_path.read_text().strip())
                    logger.info("url_threshold_loaded", threshold=self._url_threshold, path=str(threshold_path))
                except (ValueError, OSError) as e:
                    self._url_threshold = None
                    logger.warning("url_threshold_load_failed", path=str(threshold_path), error=str(e))
            else:
                self._url_threshold = None
                logger.debug("url_threshold_not_found", path=str(threshold_path))

            file_hash = self._compute_file_hash(model_path)
            classes_raw = getattr(self._url_model, "classes_", ["safe", "suspicious", "high_risk"]).tolist()
            if self._url_label_map is not None:
                reverse_map = {v: k for k, v in self._url_label_map.items()}
                classes = [reverse_map.get(int(c), str(c)) for c in classes_raw]
            else:
                classes = [str(c) for c in classes_raw]

            self._metadata["url_classifier"] = ModelMetadata(
                name="url_classifier",
                version="1.0.0",
                model_type=type(self._url_model).__name__,
                classes=classes,
                loaded_at=time.time(),
                file_hash=file_hash,
            )

            # Initialize SHAP explainer for URL model
            expected = (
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
            self._init_url_explainer()

            logger.info("url_model_loaded", path=str(model_path), classes=classes)

        except Exception as e:
            logger.error("url_model_load_failed", path=str(model_path), error=str(e))
            self._url_model = None
            self._url_vectorizer = None
            self._url_explainer = None

    def _load_qr_model(self) -> None:
        """Load QR code classification model and artifacts (Phase 3 candidate).

        QR model is saved in XGBoost native format (qr_model.xgb), NOT joblib.
        Loading requires xgb.Booster() + load_model(), then predict(xgb.DMatrix(X)).
        """
        if not settings.QR_MODEL_ENABLED:
            logger.info("qr_model_disabled")
            return

        model_path = settings.QR_MODEL_PATH
        qr_dir = settings.QR_MODEL_DIR

        if not model_path.exists():
            logger.warning("qr_model_not_found", path=str(model_path))
            return
        if not XGB_AVAILABLE:
            logger.error("xgboost_not_available_qr_model_skipped")
            return

        try:
            # Load XGBoost Booster (native format)
            booster = xgb.Booster()
            booster.load_model(str(model_path))
            self._qr_model = booster

            # Load TF-IDF vectorizer (joblib-serialized sklearn TfidfVectorizer)
            tfidf_path = qr_dir / "tfidf_vectorizer.pkl"
            if tfidf_path.exists():
                self._qr_vectorizer = joblib.load(tfidf_path)
                logger.info("qr_tfidf_vectorizer_loaded", path=str(tfidf_path))
            else:
                logger.warning("qr_tfidf_vectorizer_not_found", path=str(tfidf_path))
                self._qr_vectorizer = None

            # Load structural feature names (30 features, training order)
            struct_names_path = qr_dir / "struct_feature_names.pkl"
            if struct_names_path.exists():
                self._qr_struct_feature_names = joblib.load(struct_names_path)
                logger.info("qr_struct_feature_names_loaded", path=str(struct_names_path), count=len(self._qr_struct_feature_names))
            else:
                logger.warning("qr_struct_feature_names_not_found", path=str(struct_names_path))
                self._qr_struct_feature_names = None

            # Load label map {label_string: int}
            label_map_path = qr_dir / "label_map.pkl"
            if label_map_path.exists():
                self._qr_label_map = joblib.load(label_map_path)
                logger.info("qr_label_map_loaded", path=str(label_map_path), label_map=self._qr_label_map)
            else:
                logger.warning("qr_label_map_not_found", path=str(label_map_path))
                self._qr_label_map = None

            # Load selected threshold
            threshold_path = qr_dir / "selected_threshold.txt"
            if threshold_path.exists():
                try:
                    self._qr_threshold = float(threshold_path.read_text().strip())
                    logger.info("qr_threshold_loaded", threshold=self._qr_threshold, path=str(threshold_path))
                except (ValueError, OSError) as e:
                    self._qr_threshold = None
                    logger.warning("qr_threshold_load_failed", path=str(threshold_path), error=str(e))
            else:
                self._qr_threshold = None
                logger.debug("qr_threshold_not_found", path=str(threshold_path))

            file_hash = self._compute_file_hash(model_path)
            classes = list(self._qr_label_map.keys()) if self._qr_label_map else ["benign", "malicious", "tampered"]

            self._metadata["qr_classifier"] = ModelMetadata(
                name="qr_classifier",
                version="3.0.0",
                model_type=type(self._qr_model).__name__,
                classes=classes,
                loaded_at=time.time(),
                file_hash=file_hash,
            )

            logger.info("qr_model_loaded", path=str(model_path), classes=classes)

        except Exception as e:
            logger.error("qr_model_load_failed", path=str(model_path), error=str(e))
            self._qr_model = None
            self._qr_vectorizer = None
            self._qr_struct_feature_names = None
            self._qr_label_map = None

    def _init_url_explainer(self) -> None:
        """Initialize SHAP TreeExplainer for URL model (XGBoost compatible)."""
        self._url_explainer = None
        if not SHAP_AVAILABLE:
            logger.info("shap_not_available_url_explainer_skipped")
            return
        if self._url_model is None or self._url_feature_names is None:
            logger.info("url_model_or_features_missing_explainer_skipped")
            return
        try:
            # TreeExplainer supports tree ensembles (XGBoost) directly; no background
            # matrix required. LinearExplainer is incompatible with XGBoostClassifier
            # ("unknown model type"), which previously left url shap_available=False.
            # Workaround: XGBoost model may store base_score as a string with brackets
            # (e.g., "[7.8414416E-1]" inside learner_model_param). SHAP reads base_score
            # from booster.save_raw(raw_format="ubj") via XGBTreeModelLoader, not from
            # booster.attributes()/save_config(), so neither set_attr nor load_config
            # fixes it. Patch save_raw to replace the bracketed UBJSON string with a
            # plain float string.
            try:
                booster = self._url_model.get_booster()
                _orig_save_raw = booster.save_raw

                def _fixed_save_raw(raw_format: str = "ubj") -> bytes:
                    raw = bytearray(_orig_save_raw(raw_format=raw_format))
                    if raw_format == "ubj":
                        marker = b"base_scoreSL"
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
                    return bytes(raw)

                booster.save_raw = _fixed_save_raw  # type: ignore[method-assign]
                logger.info("url_shap_base_score_raw_patch_applied")
            except Exception as fix_err:
                logger.warning("url_shap_base_score_raw_patch_failed", error=str(fix_err))

            self._url_explainer = shap.TreeExplainer(self._url_model)
            logger.info("url_shap_explainer_initialized", n_features=len(self._url_feature_names), explainer="TreeExplainer")
        except Exception as e:
            logger.warning("url_shap_explainer_init_failed", error=str(e))
            self._url_explainer = None

    def _compute_file_hash(self, path: Path) -> str:
        """Compute SHA256 hash of model file."""
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()[:16]

    # ============================================================
    # Text Classification
    # ============================================================

    async def classify_text(
        self,
        text: str,
        language: str = "auto",
    ) -> TextClassificationResult:
        """
        Classify text message for spam/phishing/scam.

        Runs in thread pool to avoid blocking event loop.
        """
        if not self.text_model_ready:
            return self._fallback_text_result(text)

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._executor,
            self._classify_text_sync,
            text,
            language,
        )

    def _classify_text_sync(self, text: str, language: str) -> TextClassificationResult:
        """Synchronous text classification (runs in thread pool)."""
        start = time.perf_counter()

        try:
            # Preprocess text
            processed_text = self._preprocess_text(text, language)

            # Vectorize
            X = self._build_text_features(processed_text)

            # Predict
            probabilities = self._text_model.predict_proba(X)[0]
            predicted_class_idx = self._select_text_class(probabilities)
            predicted_class_numeric = self._text_model.classes_[predicted_class_idx]
            # Convert numeric class to string label if label map exists
            if self._text_label_map is not None:
                # label_map is {string: int}, invert for lookup
                reverse_map = {v: k for k, v in self._text_label_map.items()}
                predicted_class = reverse_map.get(int(predicted_class_numeric), str(predicted_class_numeric))
            else:
                predicted_class = str(predicted_class_numeric)
            confidence = float(probabilities[predicted_class_idx])

            # Map to verdict and risk score
            verdict, risk_score = self._map_text_verdict(predicted_class, confidence)

            # Generate indicators (simplified - can be enhanced with SHAP)
            indicators = self._extract_text_indicators(text, probabilities)

            # Build probabilities with string label keys
            if self._text_label_map is not None:
                reverse_map = {v: k for k, v in self._text_label_map.items()}
                prob_dict = {reverse_map.get(int(c), str(c)): float(p) for c, p in zip(self._text_model.classes_, probabilities)}
            else:
                prob_dict = {str(c): float(p) for c, p in zip(self._text_model.classes_, probabilities)}

            return TextClassificationResult(
                verdict=verdict,
                risk_score=risk_score,
                confidence=confidence,
                probabilities=prob_dict,
                indicators=indicators,
            )

        except Exception as e:
            logger.error("text_classification_failed", error=str(e))
            return self._fallback_text_result(text)

    def _build_text_features(self, processed_text):
        word = self._text_vectorizer.transform([processed_text])
        char = self._text_char_vectorizer.transform([processed_text])
        X = hstack([word, char], format="csr", dtype=np.float32)

        if X.shape != (1, 50000):
            raise ValueError("Text feature shape mismatch")

        return X

    def _select_text_class(self, probabilities):
        weights = np.array([1.0, 8.0, 2.0, 1.0])
        return int(np.argmax(probabilities * weights))

    def _preprocess_text(self, text: str, language: str) -> str:
        """Preprocess text for classification."""
        # Basic preprocessing - extend for Indian languages
        text = re.sub(r"\s+", " ", text.lower().strip())
        # TODO: Add Indic language preprocessing (transliteration, tokenization)
        return text

    def _map_text_verdict(self, predicted_class: str, confidence: float) -> Tuple[str, float]:
        """Map model class to verdict and risk score."""
        class_lower = predicted_class.lower()

        if "phish" in class_lower or "scam" in class_lower or "fraud" in class_lower:
            return "high_risk", min(0.7 + confidence * 0.3, 1.0)
        elif "spam" in class_lower:
            return "suspicious", min(0.4 + confidence * 0.3, 0.7)
        elif class_lower == "safe":
            return "safe", max(0.0, 0.3 - confidence * 0.2)
        else:
            return "suspicious", 0.5


    def _text_rule_evidence(self, text):
        import re
        t = " ".join(text.lower().split())

        def has(pattern):
            return bool(re.search(pattern, t))

        credential = has(
            r"\b(password|otp|pin|cvv|passcode|credentials)\b"
        )
        request = has(
            r"\b(verify|submit|provide|enter|share|send|confirm)\b"
        )
        pressure = has(
            r"\b(suspend\w*|block\w*|restore|urgent|expire\w*)\b"
        )
        reward = has(
            r"\b(lottery|prize|winnings|reward|jackpot)\b"
        )
        payment = has(
            r"\b(pay|deposit|transfer|remit)\b"
        )
        fee = has(
            r"\b(fee|advance|processing charge|registration charge)\b"
        )
        promotion = has(
            r"\b(sale|discount|clearance|coupon|promotion|offer)\b"
        )

        if credential and request and pressure:
            label = "phishing"
            reason = "Credential request combined with account pressure"
            severity = "high"
        elif reward and payment and fee:
            label = "scam"
            reason = "Reward combined with advance payment demand"
            severity = "high"
        elif promotion:
            label = "spam"
            reason = "Promotional content detected; safety not established"
            severity = "medium"
        else:
            return []

        return [{
            "type": "hybrid_text_evidence",
            "description": reason,
            "severity": severity,
            "matched_value": label,
        }]

    def _extract_text_indicators(self, text: str, probabilities: np.ndarray) -> List[Dict[str, Any]]:
        """Extract suspicious indicators from text."""
        indicators = []
        text_lower = text.lower()

        # Keyword-based indicators (extend with more sophisticated detection)
        keyword_patterns = {
            "urgency": ["urgent", "immediately", "hurry", "expire", "last chance", "act now"],
            "financial": ["bank", "account", "otp", "password", "pin", "cvv", "transfer", "upi", "wallet"],
            "reward": ["won", "winner", "congratulations", "prize", "lottery", "reward", "claim", "free"],
            "threat": ["suspend", "close", "block", "legal", "action", "verify", "confirm", "update"],
            "shortened_url": ["bit.ly", "tinyurl", "t.co", "goo.gl", "short.ly", "ow.ly"],
        }

        for category, keywords in keyword_patterns.items():
            for kw in keywords:
                if kw in text_lower:
                    severity = "high" if category in ("financial", "shortened_url") else "medium"
                    indicators.append({
                        "type": f"keyword_{category}",
                        "description": f"Suspicious {category} keyword detected",
                        "severity": severity,
                        "matched_value": kw,
                    })
                    break  # One per category

        # URL detection
        import re
        urls = re.findall(r'https?://\S+', text)
        for url in urls:
            indicators.append({
                "type": "url_detected",
                "description": "URL found in message",
                "severity": "medium",
                "matched_value": url[:100],
            })

        indicators = self._text_rule_evidence(text) + indicators
        return indicators[:10]  # Limit indicators

    def _fallback_text_result(self, text: str) -> TextClassificationResult:
        return TextClassificationResult(
            verdict="suspicious",
            risk_score=0.5,
            confidence=0.0,
            probabilities={},
            indicators=[{
                "type": "model_unavailable",
                "description": "Classification unavailable. Safety not verified.",
                "severity": "medium",
                "matched_value": None,
            }],
        )

    # ============================================================
    # URL Classification
    # ============================================================

    async def classify_url(
        self,
        url: str,
        features: Optional[Dict[str, Any]] = None,
    ) -> URLClassificationResult:
        """
        Classify URL for phishing/malware.

        Runs in thread pool.
        """
        if not self._url_model or not self._url_feature_names:
            return self._fallback_url_result(url)

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._executor,
            self._classify_url_sync,
            url,
            features,
        )

    def _predict_url(
        self,
        features: Dict[str, Any],
        url: str,
    ) -> Tuple[np.ndarray, np.ndarray, List[float], int, int, str, float]:
        """Predict a URL and return consistent results using the 0.75 threshold.

        Shared by _classify_url_sync (scan endpoint) and explain_url (explain
        endpoint) so the two paths can never disagree on the label.

        Returns:
            (X, probabilities, feature_vector, predicted_class_idx,
             predicted_class_numeric, predicted_class_label, confidence)
        """
        structural = build_structural_matrix([url])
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

        probabilities = self._url_model.predict_proba(X)[0]
        # Apply the selected threshold (0.75 from phase7_4 training) to the
        # phishing probability column instead of raw argmax (implicit 0.5).
        # Model classes_ are [0, 1] (XGBoost trained with _relabel_binary:
        # phishing 2->1). Column 0 = safe, column 1 = phishing.
        classes = list(self._url_model.classes_)
        phish_idx = classes.index(1) if 1 in classes else int(np.argmax(probabilities))
        phish_proba = float(probabilities[phish_idx])
        threshold = self._url_threshold if self._url_threshold is not None else 0.5
        predicted_class_numeric = 1 if phish_proba >= threshold else 0
        predicted_class_idx = classes.index(int(predicted_class_numeric))
        # Convert numeric class to string label.
        # Model classes_ are [0, 1] (XGBoost trained with _relabel_binary:
        # phishing 2->1). label_map.pkl is {'safe': 0, 'phishing': 2} from the
        # original 3-class scheme, so class 1 (phishing) has no mapping in
        # reverse_map. Build the mapping from the actual model classes_:
        # 0 -> safe, 1 -> phishing.
        if self._url_label_map is not None:
            reverse_map = {v: k for k, v in self._url_label_map.items()}
            predicted_class = reverse_map.get(
                int(predicted_class_numeric),
                "phishing" if predicted_class_numeric == 1 else str(predicted_class_numeric),
            )
        else:
            predicted_class = "phishing" if predicted_class_numeric == 1 else str(predicted_class_numeric)
        confidence = float(probabilities[predicted_class_idx])
        return X, probabilities, feature_vector, predicted_class_idx, int(predicted_class_numeric), predicted_class, confidence

    def _classify_url_sync(
        self,
        url: str,
        features: Optional[Dict[str, Any]] = None,
    ) -> URLClassificationResult:
        """Synchronous URL classification."""
        try:
            # Extract features
            if features is None:
                features = self._extract_url_features(url)

            # Predict with the shared helper (0.75 threshold), consistent with
            # explain_url so the scan and explain endpoints always agree.
            _, probabilities, _, predicted_class_idx, predicted_class_numeric, predicted_class, confidence = self._predict_url(features, url)

            # Map to verdict
            verdict, risk_score = self._map_url_verdict(predicted_class, confidence, features)

            # Generate indicators
            indicators = self._extract_url_indicators(url, features)

            # Build probabilities with string label keys
            if self._url_label_map is not None:
                reverse_map = {v: k for k, v in self._url_label_map.items()}
                prob_dict = {
                    reverse_map.get(int(c), "phishing" if int(c) == 1 else str(c)): float(p)
                    for c, p in zip(self._url_model.classes_, probabilities)
                }
            else:
                prob_dict = {
                    ("phishing" if int(c) == 1 else str(c)): float(p)
                    for c, p in zip(self._url_model.classes_, probabilities)
                }

            return URLClassificationResult(
                verdict=verdict,
                risk_score=risk_score,
                confidence=confidence,
                probabilities=prob_dict,
                indicators=indicators,
            )

        except Exception as e:
            logger.error("url_classification_failed", error=str(e))
            return self._fallback_url_result(url)

    # ============================================================
    # QR Code Classification (Phase 3 candidate)
    # ============================================================

    async def classify_qr(
        self,
        payload: str,
    ) -> QRClassificationResult:
        """
        Classify a QR code payload for benign/malicious/tampered.

        Runs in thread pool to avoid blocking event loop.
        """
        if not self.qr_model_ready:
            return self._fallback_qr_result(payload)

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._executor,
            self._classify_qr_sync,
            payload,
        )

    def _classify_qr_sync(
        self,
        payload: str,
    ) -> QRClassificationResult:
        """Synchronous QR classification (runs in thread pool)."""
        start = time.perf_counter()

        try:
            # Build combined TF-IDF + structural feature vector
            X = self._build_qr_feature_vector(payload)

            # Predict with XGBoost Booster
            dmat = xgb.DMatrix(X)
            probabilities = self._qr_model.predict(dmat)[0]
            predicted_class_idx = int(np.argmax(probabilities))

            # Apply threshold to malicious probability column (class 1)
            classes = list(self._qr_model.classes_) if hasattr(self._qr_model, "classes_") else [0, 1, 2]
            malicious_idx = classes.index(1) if 1 in classes else 1
            malicious_proba = float(probabilities[malicious_idx])
            threshold = self._qr_threshold if self._qr_threshold is not None else 0.05
            predicted_class_numeric = 1 if malicious_proba >= threshold else predicted_class_idx

            # Convert numeric class to string label
            reverse_map = {v: k for k, v in self._qr_label_map.items()}
            predicted_class = reverse_map.get(int(predicted_class_numeric), str(predicted_class_numeric))
            confidence = float(probabilities[predicted_class_numeric])

            # Map to verdict and risk score
            verdict, risk_score = self._map_qr_verdict(predicted_class, confidence)

            # Generate indicators
            indicators = self._extract_qr_indicators(payload, probabilities)

            # Build probabilities with string label keys
            prob_dict = {reverse_map.get(int(c), str(c)): float(p) for c, p in zip(classes, probabilities)}

            return QRClassificationResult(
                verdict=verdict,
                risk_score=risk_score,
                confidence=confidence,
                probabilities=prob_dict,
                indicators=indicators,
            )

        except Exception as e:
            logger.error("qr_classification_failed", error=str(e))
            return self._fallback_qr_result(payload)

    def _extract_qr_structural_features(self, payload: str) -> List[float]:
        """Extract structural features from QR payload text.

        Mirrors phase3_qr_model_training.py extract_structural_features exactly
        (30 features, same order as struct_feature_names.pkl).
        """
        import re
        if not isinstance(payload, str):
            payload = str(payload) if payload is not None else ""

        feats = {}
        feats["payload_length"] = len(payload)
        feats["num_dots"] = payload.count(".")
        feats["num_slashes"] = payload.count("/")
        feats["num_at"] = payload.count("@")
        feats["num_colons"] = payload.count(":")
        feats["num_semicolons"] = payload.count(";")
        feats["num_equals"] = payload.count("=")
        feats["num_question"] = payload.count("?")
        feats["num_ampersand"] = payload.count("&")
        feats["num_percent"] = payload.count("%")
        feats["num_digits"] = sum(c.isdigit() for c in payload)
        feats["digit_ratio"] = feats["num_digits"] / max(1, len(payload))
        feats["num_upper"] = sum(c.isupper() for c in payload)
        feats["upper_ratio"] = feats["num_upper"] / max(1, len(payload))

        # Entropy
        if len(payload) > 0:
            from collections import Counter
            counts = Counter(payload)
            probs = [c / len(payload) for c in counts.values()]
            feats["entropy"] = -sum(p * np.log2(p) for p in probs)
        else:
            feats["entropy"] = 0.0

        # Suspicious keyword flags
        suspicious_keywords = [
            "phishing", "scam", "fake", "login", "verify", "account", "password",
            "credential", "bank", "paypal", "amazon", "microsoft", "apple", "google",
            "security", "update", "confirm", "validate", "authenticate", "ssn",
            "social", "security", "tax", "refund", "prize", "winner", "claim",
            "urgent", "immediate", "action", "required", "suspended", "locked",
            "expired", "renewal", "license", "dmv", "government", "federal",
            "grant", "award", "invalid", "tampered", "corrupt", "malformed"
        ]
        payload_lower = payload.lower()
        feats["has_suspicious_keyword"] = int(any(kw in payload_lower for kw in suspicious_keywords))
        feats["suspicious_keyword_count"] = sum(1 for kw in suspicious_keywords if kw in payload_lower)

        # URL-specific features
        feats["starts_with_http"] = int(payload_lower.startswith("http://"))
        feats["starts_with_https"] = int(payload_lower.startswith("https://"))
        feats["has_ip_pattern"] = int(bool(re.search(r"\d+\.\d+\.\d+\.\d+", payload)))
        feats["has_port"] = int(":" in payload and not payload_lower.startswith(("http:", "https:", "mailto:", "tel:", "wifi:")))

        # Payload type indicators
        feats["is_url"] = int(payload_lower.startswith(("http://", "https://", "www.")))
        feats["is_email"] = int(payload_lower.startswith("mailto:"))
        feats["is_tel"] = int(payload_lower.startswith("tel:"))
        feats["is_wifi"] = int(payload_lower.startswith("wifi:"))
        feats["is_vcard"] = int(payload_lower.startswith("begin:vcard"))
        feats["is_upi"] = int(payload_lower.startswith("upi:"))

        # Shortener check
        shorteners = ["bit.ly", "tinyurl", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "adf.ly"]
        feats["is_shortened"] = int(any(s in payload_lower for s in shorteners))

        # TLD suspiciousness
        suspicious_tlds = [".xyz", ".top", ".loan", ".click", ".link", ".work", ".party", ".gdn", ".bid", ".stream"]
        feats["has_suspicious_tld"] = int(any(tld in payload_lower for tld in suspicious_tlds))
        common_tlds = [".com", ".org", ".net", ".edu", ".gov", ".io", ".co", ".info", ".biz"]
        feats["has_common_tld"] = int(any(tld in payload_lower for tld in common_tlds))

        # Order must match struct_feature_names.pkl exactly
        feature_order = [
            "payload_length", "num_dots", "num_slashes", "num_at", "num_colons",
            "num_semicolons", "num_equals", "num_question", "num_ampersand",
            "num_percent", "num_digits", "digit_ratio", "num_upper", "upper_ratio",
            "entropy", "has_suspicious_keyword", "suspicious_keyword_count",
            "starts_with_http", "starts_with_https", "has_ip_pattern", "has_port",
            "is_url", "is_email", "is_tel", "is_wifi", "is_vcard", "is_upi",
            "is_shortened", "has_suspicious_tld", "has_common_tld",
        ]

        return [float(feats.get(f, 0)) for f in feature_order]

    def _build_qr_feature_vector(self, payload: str) -> np.ndarray:
        """Build combined TF-IDF + structural feature vector for QR classification.

        Produces 5030 dims: 5000 TF-IDF char n-gram features + 30 structural features,
        matching the training pipeline.
        """
        # TF-IDF features (1 x 5000 sparse)
        tfidf_features = self._qr_vectorizer.transform([payload])

        # Structural features (1 x 30 dense)
        struct_feats = self._extract_qr_structural_features(payload)
        import scipy.sparse as sp
        struct_matrix = sp.csr_matrix([struct_feats], dtype=np.float32)

        # Combine horizontally
        combined = sp.hstack([tfidf_features, struct_matrix]).tocsr()
        return combined

    def _map_qr_verdict(self, predicted_class: str, confidence: float) -> Tuple[str, float]:
        """Map QR model class to verdict and risk score."""
        class_lower = predicted_class.lower()

        if "malicious" in class_lower:
            base_risk = 0.8
            verdict = "high_risk"
        elif "tampered" in class_lower:
            base_risk = 0.5
            verdict = "suspicious"
        else:
            base_risk = 0.1
            verdict = "safe"

        risk_score = min(base_risk + confidence * 0.2, 1.0)
        return verdict, risk_score

    def _extract_qr_indicators(self, payload: str, probabilities: np.ndarray) -> List[Dict[str, Any]]:
        """Extract suspicious indicators from QR payload."""
        indicators = []
        payload_lower = payload.lower()

        # URL shortener indicator
        shorteners = ["bit.ly", "tinyurl", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "adf.ly"]
        if any(s in payload_lower for s in shorteners):
            indicators.append({
                "type": "url_shortener",
                "description": "QR payload uses a URL shortening service (hides true destination)",
                "severity": "high",
                "matched_value": payload,
            })

        # IP address in payload
        import re
        if re.search(r"\d+\.\d+\.\d+\.\d+", payload):
            indicators.append({
                "type": "ip_address_in_payload",
                "description": "QR payload contains an IP address",
                "severity": "high",
                "matched_value": payload,
            })

        # Suspicious scheme
        if payload_lower.startswith(("javascript:", "data:", "vbscript:", "mocha:", "livescript:")):
            indicators.append({
                "type": "unsafe_scheme",
                "description": "QR payload uses an unsafe URI scheme",
                "severity": "high",
                "matched_value": payload,
            })

        # Suspicious keywords
        suspicious_keywords = ["phishing", "scam", "fake", "login", "verify", "account", "password", "credential", "urgent", "suspended", "locked"]
        found = [kw for kw in suspicious_keywords if kw in payload_lower]
        if found:
            indicators.append({
                "type": "suspicious_keywords",
                "description": f"QR payload contains suspicious keywords: {', '.join(found)}",
                "severity": "medium",
                "matched_value": ", ".join(found),
            })

        return indicators

    def _fallback_qr_result(self, payload: str) -> QRClassificationResult:
        return QRClassificationResult(
            verdict="suspicious",
            risk_score=0.5,
            confidence=0.0,
            probabilities={},
            indicators=[{
                "type": "model_unavailable",
                "description": "Classification unavailable. Safety not verified.",
                "severity": "medium",
                "matched_value": None,
            }],
        )

    def _extract_url_features(self, url: str) -> Dict[str, Any]:
        """Extract lexical and domain features from URL.

        Mirrors the phase7_4 training pipeline (extract_url_features_27) exactly:
        - regex URL parsing (not urlparse)
        - domain_lookup stores (safe_count, phish_count) tuples
        - digit_count counted over the full URL string
        - matching SUSPICIOUS_TLDS / SUSPICIOUS_KEYWORDS sets
        """
        import re
        import math

        u = str(url)
        parsed = re.match(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*)://([^/?#]+)(.*)$", u)
        if parsed:
            domain = parsed.group(1).lower()
            rest = parsed.group(2)
        else:
            parts = u.split("/", 1)
            domain = parts[0].lower()
            rest = u[len(domain):]
        host_part = domain.split(":")[0]

        path = rest.split("?", 1)[0]
        query = rest.split("?", 1)[1] if "?" in rest else ""

        url_length = len(u)
        domain_length = len(domain)
        path_length = len(path)
        subdomain_count = len(domain.split(".")) - 2 if domain.count(".") > 1 else 0
        has_ip = bool(re.match(r'^\d+\.\d+\.\d+\.\d+$', host_part))
        has_at_symbol = "@" in u
        has_port = ":" in domain and not domain.startswith("[")
        hyphen_count = domain.count("-")
        digit_ratio = sum(c.isdigit() for c in domain) / max(len(domain), 1)
        special_char_count = sum(1 for c in u if c in "!@#$%^&*()_+={}[]|\\:;\"'<>,?/~`")
        entropy = self._calculate_entropy(u)
        path_depth = len([p for p in path.split("/") if p])
        has_executable = any(path.endswith(ext) for ext in [".exe", ".apk", ".zip", ".rar", ".scr"])
        is_shortened = any(s in domain for s in [
            "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "short.ly",
            "is.gd", "buff.ly", "adf.ly", "bc.vc", "tiny.cc",
        ])

        tld = domain.split(".")[-1] if "." in domain else ""
        suspicious_tlds = {
            "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "link", "review",
            "country", "kim", "loan", "win", "download", "stream", "racing", "bid",
            "party", "accountant", "date", "faith",
        }
        suspicious_keywords = {
            "login", "secure", "account", "verify", "update", "signin", "sign-in",
            "bank", "paypal", "webscr", "confirm", "suspended", "locked", "alert",
            "security", "payment", "bonus", "prize", "winner", "claim",
        }

        tld_is_suspicious = 1 if tld in suspicious_tlds else 0
        digit_count = sum(c.isdigit() for c in u)
        path_special_char_count = sum(1 for c in path if c in "!@#$%^&*()_+={}[]|\\:;\"'<>,?/~`")
        query_length = len(query)
        u_lower = u.lower()
        has_suspicious_keywords = 1 if any(kw in u_lower for kw in suspicious_keywords) else 0
        www_count = u_lower.count("www")
        tld_length = len(tld)
        has_double_slash_redirect = 1 if "//" in path else 0
        percent_encoding_count = u.count("%")

        # domain_lookup stores (safe_count, phish_count) tuples — NOT dicts
        # Training builds lookup from registrable_domain (www stripped); match
        # that at inference by stripping a leading www. before lookup.
        lookup_domain = domain
        if lookup_domain.startswith("www."):
            lookup_domain = lookup_domain[4:]

        safe_count, phish_count = 0, 0
        if self._domain_lookup is not None:
            try:
                result = self._domain_lookup.get(lookup_domain, None)
                if result is not None:
                    safe_count, phish_count = result
                # Unseen domains (not in domain_lookup) fall back to all-zero
                # domain features (safe_count=0, phish_count=0). The Bayesian
                # prior fallback was rolled back because validation-set
                # evaluation showed it cannot meet the acceptance criteria
                # (macro-F1 >= 0.80 and phishing recall >= 0.90 at any
                # threshold): max VAL macro-F1 was 0.7927 at thr=0.050 with
                # phishR=0.6093, and phishR >= 0.90 only at thr=0.010 where
                # macro-F1 collapsed to 0.6672.
            except Exception:
                safe_count, phish_count = 0, 0

        total = safe_count + phish_count
        domain_seen_as_safe = 1.0 if safe_count > 0 else 0.0
        domain_seen_as_phishing = 1.0 if phish_count > 0 else 0.0
        domain_phish_ratio = phish_count / max(total, 1)
        domain_sample_count_log = math.log1p(total)

        features = {
            # Lexical features
            "url_length": url_length,
            "domain_length": domain_length,
            "path_length": path_length,
            "subdomain_count": subdomain_count,
            "has_ip": has_ip,
            "has_at_symbol": has_at_symbol,
            "has_port": has_port,
            "hyphen_count": hyphen_count,
            "digit_ratio": digit_ratio,
            "special_char_count": special_char_count,
            "entropy": entropy,

            # Path features
            "path_depth": path_depth,
            "has_executable": has_executable,

            # tld string (not a model feature, kept for reference)
            "tld": tld,
            "is_shortened": is_shortened,

            # Phase 7.2 engineered features
            "tld_is_suspicious": tld_is_suspicious,
            "digit_count": digit_count,
            "path_special_char_count": path_special_char_count,
            "query_length": query_length,
            "has_suspicious_keywords": has_suspicious_keywords,
            "www_count": www_count,
            "tld_length": tld_length,
            "has_double_slash_redirect": has_double_slash_redirect,
            "percent_encoding_count": percent_encoding_count,

            # Domain lookup features
            "domain_seen_as_safe": domain_seen_as_safe,
            "domain_seen_as_phishing": domain_seen_as_phishing,
            "domain_phish_ratio": domain_phish_ratio,
            "domain_sample_count_log": domain_sample_count_log,
        }

        return features

    def _features_to_vector(self, features: Dict[str, Any]) -> List[float]:
        """Convert feature dict to vector matching training format.

        Produces all 27 features in the same order as url_feature_names.pkl
        (23 lexical + 4 domain-based), matching the phase7_4 training pipeline.
        """
        # Define expected feature order (must match training - 27 features)
        feature_order = [
            "url_length", "domain_length", "path_length", "subdomain_count",
            "has_ip", "has_at_symbol", "has_port", "hyphen_count",
            "digit_ratio", "special_char_count", "entropy",
            "path_depth", "has_executable", "is_shortened",
            "tld_is_suspicious", "digit_count", "path_special_char_count",
            "query_length", "has_suspicious_keywords", "www_count",
            "tld_length", "has_double_slash_redirect", "percent_encoding_count",
            "domain_seen_as_safe", "domain_seen_as_phishing",
            "domain_phish_ratio", "domain_sample_count_log",
        ]

        vector = []
        for f in feature_order:
            val = features.get(f, 0)
            if isinstance(val, bool):
                val = 1.0 if val else 0.0
            vector.append(float(val))

        return vector

    def _calculate_entropy(self, s: str) -> float:
        """Calculate Shannon entropy of string."""
        if not s:
            return 0.0
        from collections import Counter
        import math
        counts = Counter(s)
        length = len(s)
        return -sum((c / length) * math.log2(c / length) for c in counts.values())

    def _map_url_verdict(self, predicted_class: str, confidence: float, features: Dict[str, Any]) -> Tuple[str, float]:
        """Map URL model class to verdict and risk score."""
        class_lower = predicted_class.lower()

        # Base mapping
        if "phish" in class_lower or "scam" in class_lower or "malware" in class_lower:
            base_risk = 0.8
            verdict = "high_risk"
        elif "spam" in class_lower or "suspicious" in class_lower:
            base_risk = 0.5
            verdict = "suspicious"
        else:
            base_risk = 0.1
            verdict = "safe"

        # Adjust based on features
        risk_score = base_risk

        if features.get("is_shortened"):
            risk_score = min(risk_score + 0.15, 1.0)
        if features.get("has_ip"):
            risk_score = min(risk_score + 0.2, 1.0)
        if features.get("has_at_symbol"):
            risk_score = min(risk_score + 0.15, 1.0)
        if features.get("subdomain_count", 0) > 3:
            risk_score = min(risk_score + 0.1, 1.0)

        return verdict, risk_score

    def _extract_url_indicators(self, url: str, features: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract suspicious indicators from URL features."""
        indicators = []

        if features.get("is_shortened"):
            indicators.append({
                "type": "url_shortener",
                "description": "URL uses a shortening service (hides true destination)",
                "severity": "high",
                "matched_value": url,
            })

        if features.get("has_ip"):
            indicators.append({
                "type": "ip_address_in_url",
                "description": "URL uses IP address instead of domain name",
                "severity": "high",
                "matched_value": url,
            })

        if features.get("has_at_symbol"):
            indicators.append({
                "type": "at_symbol_in_url",
                "description": "URL contains @ symbol (credential theft technique)",
                "severity": "high",
                "matched_value": url,
            })

        if features.get("subdomain_count", 0) > 3:
            indicators.append({
                "type": "excessive_subdomains",
                "description": f"Excessive subdomains ({features['subdomain_count']}) - potential spoofing",
                "severity": "medium",
                "matched_value": url,
            })

        if features.get("hyphen_count", 0) > 2:
            indicators.append({
                "type": "excessive_hyphens",
                "description": "Domain contains many hyphens (typosquatting indicator)",
                "severity": "medium",
                "matched_value": url,
            })

        return indicators

    def _fallback_url_result(self, url: str) -> URLClassificationResult:
        return URLClassificationResult(
            verdict="suspicious",
            risk_score=0.5,
            confidence=0.0,
            probabilities={},
            indicators=[{
                "type": "model_unavailable",
                "description": "Classification unavailable. Safety not verified.",
                "severity": "medium",
                "matched_value": None,
            }],
        )

    # ============================================================
    # SHAP Explanations
    # ============================================================

    def explain_text(self, text: str, language: str = "auto") -> Dict[str, Any]:
        """
        Generate SHAP explanation for text classification.

        Returns dict with:
        - ml_explanation: list of {feature, value, contribution, direction} for top contributing features
        - rule_explanation: list of rule-based indicators (from _extract_text_indicators)
        - threat_intel_explanation: empty list (filled by scan endpoints)
        - predicted_class: the predicted class label
        - confidence: prediction confidence
        - shap_available: whether SHAP was used
        """
        # Default response structure
        result = {
            "ml_explanation": [],
            "rule_explanation": [],
            "threat_intel_explanation": [],
            "predicted_class": None,
            "confidence": 0.0,
            "shap_available": False,
        }

        if not self.text_model_ready:
            result["rule_explanation"] = self._extract_text_indicators(text, np.array([0.33, 0.34, 0.33]))
            return result

        try:
            # Preprocess and vectorize
            processed_text = self._preprocess_text(text, language)
            X = self._build_text_features(processed_text)

            # Get prediction
            probabilities = self._text_model.predict_proba(X)[0]
            predicted_class_idx = self._select_text_class(probabilities)
            predicted_class_numeric = self._text_model.classes_[predicted_class_idx]
            if self._text_label_map is not None:
                reverse_map = {v: k for k, v in self._text_label_map.items()}
                predicted_class = reverse_map.get(int(predicted_class_numeric), str(predicted_class_numeric))
            else:
                predicted_class = str(predicted_class_numeric)
            confidence = float(probabilities[predicted_class_idx])

            result["predicted_class"] = predicted_class
            result["confidence"] = confidence

            # Rule-based explanation (keywords, URLs, etc.)
            result["rule_explanation"] = self._extract_text_indicators(text, probabilities)

            # SHAP-based ML explanation
            if SHAP_AVAILABLE and self._text_explainer is not None:
                try:
                    shap_values = self._text_explainer.shap_values(X)
                    # shap_values shape: (1, n_features, n_classes) for multi-class
                    # We want values for the predicted class
                    if isinstance(shap_values, list):
                        # Some SHAP versions return list per class
                        class_shap = shap_values[predicted_class_idx][0]
                    else:
                        class_shap = shap_values[0, :, predicted_class_idx]

                    # Get feature names from vectorizer
                    feature_names = np.concatenate([
                        ["word:" + f for f in self._text_vectorizer.get_feature_names_out()],
                        ["char:" + f for f in self._text_char_vectorizer.get_feature_names_out()]
                    ])

                    # Find non-zero features in this sample
                    non_zero_indices = X.nonzero()[1]

                    contributions = []
                    for idx in non_zero_indices:
                        feature = feature_names[idx]
                        value = X[0, idx]
                        contribution = float(class_shap[idx])
                        direction = "positive" if contribution > 0 else "negative"
                        contributions.append({
                            "feature": feature,
                            "value": float(value),
                            "contribution": abs(contribution),
                            "direction": direction,
                            "raw_contribution": contribution,
                        })

                    # Sort by absolute contribution magnitude
                    contributions.sort(key=lambda x: x["contribution"], reverse=True)

                    # Take top 10
                    result["ml_explanation"] = contributions[:10]
                    result["shap_available"] = True

                except Exception as e:
                    logger.warning("text_shap_explanation_failed", error=str(e))
                    result["shap_available"] = False
            else:
                result["shap_available"] = False

        except Exception as e:
            logger.error("text_explanation_failed", error=str(e))

        return result

    async def explain_text_async(self, text: str, language: str = "auto") -> Dict[str, Any]:
        """Async wrapper for explain_text."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self._executor, self.explain_text, text, language)

    def explain_url(self, url: str, features: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Generate SHAP explanation for URL classification.

        Returns dict with:
        - ml_explanation: list of {feature, value, contribution, direction} for top contributing features
        - rule_explanation: list of rule-based indicators (from _extract_url_indicators)
        - threat_intel_explanation: empty list (filled by scan endpoints)
        - predicted_class: the predicted class label
        - confidence: prediction confidence
        - shap_available: whether SHAP was used
        """
        result = {
            "ml_explanation": [],
            "rule_explanation": [],
            "threat_intel_explanation": [],
            "predicted_class": None,
            "confidence": 0.0,
            "shap_available": False,
        }

        if not self._url_model or not self._url_feature_names:
            if features is None:
                features = self._extract_url_features(url)
            result["rule_explanation"] = self._extract_url_indicators(url, features)
            return result

        try:
            # Extract features if not provided
            if features is None:
                features = self._extract_url_features(url)

            # Predict with the shared helper (0.75 threshold), consistent with
            # classify_url so the scan and explain endpoints always agree.
            X, probabilities, feature_vector, predicted_class_idx, predicted_class_numeric, predicted_class, confidence = self._predict_url(features, url)

            result["predicted_class"] = predicted_class
            result["confidence"] = confidence

            # Rule-based explanation
            result["rule_explanation"] = self._extract_url_indicators(url, features)

            # SHAP-based ML explanation
            if SHAP_AVAILABLE and self._url_explainer is not None:
                try:
                    shap_values = self._url_explainer.shap_values(X)
                    if isinstance(shap_values, list):
                        class_shap = shap_values[predicted_class_idx][0]
                    elif shap_values.ndim == 3:
                        # Multi-class: (n_samples, n_features, n_classes)
                        class_shap = shap_values[0, :, predicted_class_idx]
                    else:
                        # Binary TreeExplainer: (n_samples, n_features)
                        class_shap = shap_values[0, :]

                    contributions = []
                    for i, feature in enumerate(self._url_feature_names):
                        value = feature_vector[i]
                        contribution = float(class_shap[i])
                        direction = "positive" if contribution > 0 else "negative"
                        contributions.append({
                            "feature": feature,
                            "value": value,
                            "contribution": abs(contribution),
                            "direction": direction,
                            "raw_contribution": contribution,
                        })

                    contributions.sort(key=lambda x: x["contribution"], reverse=True)
                    result["ml_explanation"] = contributions[:10]
                    result["shap_available"] = True

                except Exception as e:
                    logger.warning("url_shap_explanation_failed", error=str(e))
                    result["shap_available"] = False
            else:
                result["shap_available"] = False

        except Exception as e:
            logger.error("url_explanation_failed", error=str(e))

        return result

    async def explain_url_async(self, url: str, features: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Async wrapper for explain_url."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self._executor, self.explain_url, url, features)

    # ============================================================
    # Metadata & Health
    # ============================================================

    def get_metadata(self) -> Dict[str, ModelMetadata]:
        """Get metadata for all loaded models."""
        return self._metadata

    def get_health(self) -> Dict[str, Any]:
        """Get health status of ML models."""
        return {
            "text_classifier": {
                "loaded": self._text_model is not None,
                "vectorizer_loaded": self._text_vectorizer is not None,
                "ready": self.text_model_ready,
                "metadata": self._metadata.get("text_classifier").model_dump() if "text_classifier" in self._metadata else None,
            },
            "url_classifier": {
                "loaded": self._url_model is not None,
                "feature_names_loaded": self._url_feature_names is not None,
                "ready": self.url_model_ready,
                "metadata": self._metadata.get("url_classifier").model_dump() if "url_classifier" in self._metadata else None,
            },
            "overall_ready": self.is_ready,
            "executor_threads": self._executor._max_workers,
        }

    async def shutdown(self) -> None:
        """Graceful shutdown."""
        logger.info("shutting_down_ml_model_manager")
        self._executor.shutdown(wait=True)


# Global instance getter
_model_manager: Optional[MLModelManager] = None


def get_model_manager() -> MLModelManager:
    """Get or create the global ML model manager instance."""
    global _model_manager
    if _model_manager is None:
        _model_manager = MLModelManager()
    return _model_manager