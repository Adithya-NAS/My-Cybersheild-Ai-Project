"""
Image CNN (MobileNetV3 Large) inference module - opt-in detection evidence.

Loads a TorchScript CPU model exported from a MobileNetV3 Large binary
phishing/safe image classifier trained locally. The CNN is opt-in and disabled
by default via IMAGE_CNN_ENABLED; when disabled all inference returns a
disabled/not-ready result so existing OCR + text ML behavior is unchanged.

Thread-safe lazy loading via singleton pattern and ThreadPoolExecutor, matching
the conventions in app/core/ml_models.py.
"""

import asyncio
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import structlog
from PIL import Image
from pydantic import BaseModel, Field
import torch
import torchvision.transforms as T

from app.config import settings

logger = structlog.get_logger(__name__)

# ImageNet normalization constants (matches training/export preprocessing)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Class mapping from the trained model contract (class_to_idx: phishing=0, safe=1)
CLASS_IDX_TO_LABEL = {0: "phishing", 1: "safe"}
CLASS_LABEL_TO_IDX = {"phishing": 0, "safe": 1}

# Input image size expected by the exported model
INPUT_SIZE = 224
RESIZE_SHORTER_SIDE = 232


class ImageCNNResult(BaseModel):
    """Image CNN classification result."""

    verdict: str = Field(..., description="Verdict: safe / high_risk")
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Risk score 0.0-1.0")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence")
    probabilities: Dict[str, float] = Field(
        default_factory=dict,
        description="Class probabilities keyed by label (phishing, safe)",
    )
    indicators: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Suspicious indicators from the CNN prediction",
    )
    enabled: bool = Field(
        default=False,
        description="Whether the image CNN feature flag is enabled",
    )
    model_ready: bool = Field(
        default=False,
        description="Whether the TorchScript model is loaded and ready",
    )
    latency_ms: float = Field(
        default=0.0,
        description="Inference latency in milliseconds",
    )


class ImageCNN:
    """
    Singleton manager for the image CNN TorchScript model.

    Handles:
    - Lazy loading of the TorchScript model (gated behind IMAGE_CNN_ENABLED)
    - Preprocessing: Resize(232 shorter side) + CenterCrop(224) + ImageNet normalize
    - Thread-safe inference via thread pool
    - Graceful degradation when disabled or model unavailable
    """

    _instance: Optional["ImageCNN"] = None
    _initialized: bool = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._model: Optional[torch.jit.ScriptModule] = None
        self._model_path: Optional[Path] = None
        self._enabled: bool = bool(settings.IMAGE_CNN_ENABLED)
        self._executor = ThreadPoolExecutor(max_workers=2)
        self._latency_ms: float = 0.0
        self._initialized = True

        logger.info(
            "image_cnn_initialized",
            enabled=self._enabled,
            model_path=str(settings.IMAGE_CNN_MODEL_PATH),
        )

    @property
    def enabled(self) -> bool:
        """Whether the image CNN feature flag is enabled."""
        return self._enabled

    @property
    def model_ready(self) -> bool:
        """Whether the TorchScript model is loaded and ready for inference."""
        return self._model is not None

    def load_model(self) -> None:
        """Load the TorchScript model from disk. No-op if disabled or already loaded."""
        if not self._enabled:
            logger.info("image_cnn_disabled_skipping_load")
            return
        if self._model is not None:
            return

        model_path = settings.IMAGE_CNN_MODEL_PATH
        if not model_path.exists():
            logger.warning(
                "image_cnn_model_not_found",
                path=str(model_path),
                enabled=self._enabled,
            )
            return

        try:
            start = time.perf_counter()
            # Load TorchScript model on CPU
            self._model = torch.jit.load(str(model_path), map_location="cpu")
            self._model.eval()
            self._model_path = model_path
            load_ms = int((time.perf_counter() - start) * 1000)
            logger.info(
                "image_cnn_model_loaded",
                path=str(model_path),
                load_ms=load_ms,
            )
        except Exception as e:
            logger.error("image_cnn_model_load_failed", path=str(model_path), error=str(e))
            self._model = None

    def _preprocess(self, image_bytes: bytes) -> torch.Tensor:
        """
        Preprocess image bytes to a model-ready tensor.

        Matches the training/export contract:
        Resize(shorter_side=232) + CenterCrop(224) + ToTensor + ImageNet normalize.
        Returns a tensor of shape (1, 3, 224, 224) on CPU.
        """
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        transform = T.Compose(
            [
                T.Resize(RESIZE_SHORTER_SIDE),
                T.CenterCrop(INPUT_SIZE),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        tensor = transform(image).unsqueeze(0)  # (1, 3, 224, 224)
        return tensor

    def _classify_sync(self, image_bytes: bytes) -> ImageCNNResult:
        """Synchronous classification (runs in thread pool)."""
        start = time.perf_counter()

        result = ImageCNNResult(
            verdict="suspicious",
            risk_score=0.5,
            confidence=0.0,
            indicators=[
                {
                    "type": "cnn_disabled",
                    "description": "Image CNN is disabled; OCR + text ML evidence used instead",
                    "severity": "low",
                    "matched_value": None,
                }
            ],
            enabled=self._enabled,
            model_ready=False,
        )

        if not self._enabled:
            return result

        if self._model is None:
            self.load_model()

        if self._model is None:
            result.indicators = [
                {
                    "type": "cnn_model_unavailable",
                    "description": "Image CNN enabled but model failed to load; falling back to OCR + text ML",
                    "severity": "low",
                    "matched_value": None,
                }
            ]
            return result

        try:
            input_tensor = self._preprocess(image_bytes)
            with torch.no_grad():
                logits = self._model(input_tensor)
                if tuple(logits.shape) != (1, 2):
                    raise ValueError("Invalid CNN output shape")
                if not torch.isfinite(logits).all().item():
                    raise ValueError("Non-finite CNN output")
                probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

            phishing_idx = CLASS_LABEL_TO_IDX["phishing"]
            safe_idx = CLASS_LABEL_TO_IDX["safe"]
            phishing_prob = float(probabilities[phishing_idx])
            safe_prob = float(probabilities[safe_idx])
            predicted_idx = int(np.argmax(probabilities))
            predicted_label = CLASS_IDX_TO_LABEL[predicted_idx]
            confidence = float(probabilities[predicted_idx])

            # Verdict mapping: phishing -> high_risk, safe -> safe
            if predicted_label == "phishing":
                verdict = "high_risk"
                risk_score = min(0.7 + phishing_prob * 0.3, 1.0)
            else:
                verdict = "safe"
                risk_score = max(0.0, 0.3 - safe_prob * 0.2)

            latency_ms = int((time.perf_counter() - start) * 1000)
            self._latency_ms = latency_ms

            indicators = [
                {
                    "type": "image_cnn_prediction",
                    "description": f"Image CNN predicted {predicted_label} with confidence {confidence:.2f}",
                    "severity": "high" if predicted_label == "phishing" else "low",
                    "matched_value": predicted_label,
                }
            ]

            result = ImageCNNResult(
                verdict=verdict,
                risk_score=risk_score,
                confidence=confidence,
                probabilities={"phishing": phishing_prob, "safe": safe_prob},
                indicators=indicators,
                enabled=self._enabled,
                model_ready=True,
                latency_ms=float(latency_ms),
            )

        except Exception as e:
            logger.error("image_cnn_classification_failed", error=str(e))
            result.indicators = [
                {
                    "type": "cnn_inference_error",
                    "description": "Image CNN inference failed; falling back to OCR + text ML",
                    "severity": "low",
                    "matched_value": None,
                }
            ]

        return result

    async def classify_image(self, image_bytes: bytes) -> ImageCNNResult:
        """
        Classify an image for phishing/safe content.

        Runs inference in the thread pool to avoid blocking the event loop.
        Returns a disabled result when the CNN flag is off.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self._executor, self._classify_sync, image_bytes)

    def get_health(self) -> Dict[str, Any]:
        """Get health status of the image CNN."""
        return {
            "enabled": self._enabled,
            "model_ready": self.model_ready,
            "model_path": str(settings.IMAGE_CNN_MODEL_PATH) if self._enabled else None,
            "latency_ms": self._latency_ms,
        }

    async def shutdown(self) -> None:
        """Graceful shutdown."""
        logger.info("shutting_down_image_cnn")
        self._executor.shutdown(wait=True)


# Global instance getter
_image_cnn: Optional[ImageCNN] = None


def get_image_cnn() -> ImageCNN:
    """Get or create the global ImageCNN instance."""
    global _image_cnn
    if _image_cnn is None:
        _image_cnn = ImageCNN()
    return _image_cnn
