"""
Tests for SHAP-based XAI explainability functionality.

Tests the MLModelManager explain_text/explain_url methods directly,
verifying SHAP contributions, direction, confidence, and graceful
degradation when SHAP is unavailable.
"""
import asyncio
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.ml_models import get_model_manager, SHAP_AVAILABLE  # noqa: E402


class TestSHAPAvailability:
    """Verify SHAP availability flag is consistent."""

    def test_shap_available_flag_is_bool(self):
        assert isinstance(SHAP_AVAILABLE, bool)


class TestTextExplanation:
    """Tests for explain_text / explain_text_async."""

    @pytest.fixture(autouse=True)
    def _load_models(self):
        m = get_model_manager()
        m.load_models()
        yield

    @pytest.mark.asyncio
    async def test_explain_text_suspicious(self):
        manager = get_model_manager()
        result = await manager.explain_text_async(
            "Congratulations! You won a lottery. Click bit.ly/xyz to claim now!",
            "auto",
        )

        assert result["shap_available"] is True
        assert result["predicted_class"] in ("spam", "scam", "phishing", "safe")
        assert isinstance(result["confidence"], float)
        assert 0.0 <= result["confidence"] <= 1.0
        assert isinstance(result["ml_explanation"], list)
        assert isinstance(result["rule_explanation"], list)
        assert isinstance(result["threat_intel_explanation"], list)

        # For suspicious text, top contributions should be positive
        if result["ml_explanation"]:
            top = result["ml_explanation"][0]
            assert "feature" in top
            assert "value" in top
            assert "contribution" in top
            assert "direction" in top
            assert "raw_contribution" in top
            assert top["contribution"] >= 0.0
            assert top["direction"] in ("positive", "negative")

    @pytest.mark.asyncio
    async def test_explain_text_safe(self):
        manager = get_model_manager()
        result = await manager.explain_text_async("Hello, how are you doing today?", "auto")

        assert result["shap_available"] is True
        assert result["predicted_class"] == "safe"
        assert isinstance(result["ml_explanation"], list)
        assert result["confidence"] >= 0.0

    @pytest.mark.asyncio
    async def test_explain_text_structure(self):
        manager = get_model_manager()
        result = await manager.explain_text_async("Click here now to verify your account", "auto")

        # Verify top-level keys
        for key in ("ml_explanation", "rule_explanation", "threat_intel_explanation",
                     "predicted_class", "confidence", "shap_available"):
            assert key in result, f"Missing key: {key}"

        # Verify MLFeatureContribution structure
        for contrib in result["ml_explanation"]:
            assert isinstance(contrib["feature"], str)
            assert isinstance(contrib["value"], (int, float))
            assert contrib["contribution"] >= 0.0
            assert contrib["direction"] in ("positive", "negative")
            assert isinstance(contrib["raw_contribution"], (int, float))

        # Verify at most 10 contributions returned
        assert len(result["ml_explanation"]) <= 10

    @pytest.mark.asyncio
    async def test_explain_text_sync_and_async_consistent(self):
        manager = get_model_manager()
        sync_result = manager.explain_text("Hello world test message", "auto")
        async_result = await manager.explain_text_async("Hello world test message", "auto")

        assert sync_result["predicted_class"] == async_result["predicted_class"]
        assert sync_result["shap_available"] == async_result["shap_available"]
        assert len(sync_result["ml_explanation"]) == len(async_result["ml_explanation"])


class TestURLExplanation:
    """Tests for explain_url / explain_url_async."""

    @pytest.fixture(autouse=True)
    def _load_models(self):
        m = get_model_manager()
        m.load_models()
        yield

    @pytest.mark.asyncio
    async def test_explain_url_suspicious(self):
        manager = get_model_manager()
        result = await manager.explain_url_async("https://bit.ly/suspicious-link")

        assert result["shap_available"] is True
        assert result["predicted_class"] in ("safe", "spam", "phishing", "scam")
        assert isinstance(result["confidence"], float)
        assert 0.0 <= result["confidence"] <= 1.0
        assert isinstance(result["ml_explanation"], list)
        assert isinstance(result["rule_explanation"], list)

    @pytest.mark.asyncio
    async def test_explain_url_safe(self):
        manager = get_model_manager()
        result = await manager.explain_url_async("https://www.google.com")

        assert result["shap_available"] is True
        assert result["predicted_class"] == "safe"
        assert isinstance(result["ml_explanation"], list)

    @pytest.mark.asyncio
    async def test_explain_url_structure(self):
        manager = get_model_manager()
        result = await manager.explain_url_async("http://192.168.1.1/login?verify=account")

        for key in ("ml_explanation", "rule_explanation", "threat_intel_explanation",
                     "predicted_class", "confidence", "shap_available"):
            assert key in result, f"Missing key: {key}"

        for contrib in result["ml_explanation"]:
            assert isinstance(contrib["feature"], str)
            assert isinstance(contrib["value"], (int, float))
            assert contrib["contribution"] >= 0.0
            assert contrib["direction"] in ("positive", "negative")
            assert isinstance(contrib["raw_contribution"], (int, float))

        assert len(result["ml_explanation"]) <= 10

    @pytest.mark.asyncio
    async def test_explain_url_sync_and_async_consistent(self):
        manager = get_model_manager()
        sync_result = manager.explain_url("https://example.com")
        async_result = await manager.explain_url_async("https://example.com")

        assert sync_result["predicted_class"] == async_result["predicted_class"]
        assert sync_result["shap_available"] == async_result["shap_available"]


class TestGracefulDegradation:
    """Tests that explanations degrade gracefully when models or SHAP are missing."""

    def test_explain_text_without_model(self):
        from app.core.ml_models import MLModelManager
        manager = MLModelManager.__new__(MLModelManager)
        manager._text_model = None
        manager._text_vectorizer = None
        manager._text_explainer = None

        result = manager.explain_text("test text", "auto")
        assert result["shap_available"] is False
        assert result["ml_explanation"] == []
        assert result["predicted_class"] is None

    def test_explain_url_without_model(self):
        from app.core.ml_models import MLModelManager
        manager = MLModelManager.__new__(MLModelManager)
        manager._url_model = None
        manager._url_feature_names = None
        manager._url_explainer = None

        result = manager.explain_url("https://example.com")
        assert result["shap_available"] is False
        assert result["ml_explanation"] == []
        assert result["predicted_class"] is None
