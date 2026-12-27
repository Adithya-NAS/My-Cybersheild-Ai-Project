"""
OCR Pipeline - Text extraction from images using EasyOCR.
Supports English ('en') and Hindi ('hi'); Kannada ('kn') model is not
cached locally so it is not loaded by default.
"""
import asyncio
import re
from typing import List, Optional

import easyocr
import numpy as np
import structlog
from PIL import Image

from app.config import settings

logger = structlog.get_logger(__name__)


# Global OCR reader instance (lazy initialization)
_ocr_reader: Optional[easyocr.Reader] = None
_ocr_lock = asyncio.Lock()


async def get_ocr_reader() -> easyocr.Reader:
    """Get or initialize EasyOCR reader."""
    global _ocr_reader
    if _ocr_reader is None:
        async with _ocr_lock:
            if _ocr_reader is None:
                # Initialize with languages: English, Hindi
                # EasyOCR supports: 'en', 'hi', 'kn' (Kannada model not cached locally)
                loop = asyncio.get_event_loop()
                _ocr_reader = await loop.run_in_executor(
                    None,
                    lambda: easyocr.Reader(
                        ['en', 'hi'],
                        gpu=settings.USE_GPU,
                        model_storage_directory=settings.MODEL_CACHE_DIR,
                        download_enabled=False,
                        verbose=False,
                    ),
                )
    return _ocr_reader


async def extract_text_from_image(image_bytes: bytes) -> str:
    """
    Extract text from image using EasyOCR.

    Args:
        image_bytes: Raw image bytes

    Returns:
        Extracted text as string
    """
    try:
        reader = await get_ocr_reader()

        # Preprocess image to improve OCR accuracy (contrast, sharpness, resize)
        processed_bytes = await preprocess_image_for_ocr(image_bytes)

        # Convert bytes to numpy array
        from io import BytesIO
        image = Image.open(BytesIO(processed_bytes))

        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')

        image_np = np.array(image)

        # Run OCR in thread pool
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            lambda: reader.readtext(image_np, detail=0, paragraph=True),
        )

        # Combine results
        text = "\n".join(results) if results else ""

        # Clean up text
        text = _clean_ocr_text(text)

        return text

    except Exception as e:
        # Distinguish OCR failure from a successful empty result.
        logger.warning("ocr_extraction_failed", error=str(e))
        raise RuntimeError("OCR extraction failed") from e


async def extract_urls_from_image(image_bytes: bytes) -> List[str]:
    """
    Extract URLs from image by running OCR and then URL detection.

    Reuses the text already extracted by extract_text_from_image to avoid
    running OCR twice.

    Args:
        image_bytes: Raw image bytes

    Returns:
        List of extracted URLs
    """
    text = await extract_text_from_image(image_bytes)
    if not text:
        return []

    from app.utils.helpers import extract_urls
    return extract_urls(text)


def _clean_ocr_text(text: str) -> str:
    """Clean and normalize OCR extracted text."""
    if not text:
        return ""

    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)

    # Fix common OCR errors for Indian context
    replacements = {
        # Common OCR mistakes
        '₹': 'Rs.',
        '₹': 'Rs',
        '₹': 'Rupees',
        '|': 'I',
        '0': 'O',  # Context-dependent, be careful
    }

    # Normalize whitespace
    text = text.strip()

    return text


def detect_language(text: str) -> str:
    """
    Detect primary language of text.

    Returns: 'en', 'hi', 'kn', or 'mixed'
    """
    if not text:
        return "en"

    # Count Devanagari characters (Hindi)
    devanagari_count = len(re.findall(r'[ऀ-ॿ]', text))

    # Count Kannada characters
    kannada_count = len(re.findall(r'[ಀ-೿]', text))

    # Count Latin characters
    latin_count = len(re.findall(r'[a-zA-Z]', text))

    total = devanagari_count + kannada_count + latin_count

    if total == 0:
        return "en"

    # Determine dominant script
    if devanagari_count > total * 0.5:
        return "hi"
    elif kannada_count > total * 0.5:
        return "kn"
    elif devanagari_count > 0 and kannada_count > 0:
        return "mixed"
    elif devanagari_count > 0 or kannada_count > 0:
        return "mixed"
    else:
        return "en"


async def preprocess_image_for_ocr(image_bytes: bytes) -> bytes:
    """
    Preprocess image to improve OCR accuracy.

    Applies:
    - Grayscale conversion
    - Contrast enhancement
    - Noise reduction
    - Resize if too small/large
    """
    try:
        from io import BytesIO
        from PIL import Image, ImageEnhance, ImageFilter

        image = Image.open(BytesIO(image_bytes))

        # Convert to RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Resize if too small (min 800px width for better OCR)
        if image.width < 800:
            ratio = 800 / image.width
            new_size = (800, int(image.height * ratio))
            image = image.resize(new_size, Image.Resampling.LANCZOS)

        # Resize if too large (max 2000px for performance)
        if image.width > 2000:
            ratio = 2000 / image.width
            new_size = (2000, int(image.height * ratio))
            image = image.resize(new_size, Image.Resampling.LANCZOS)

        # Enhance contrast
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.5)

        # Enhance sharpness
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(1.2)

        # Convert to grayscale
        image = image.convert('L')

        # Save to bytes
        output = BytesIO()
        image.save(output, format='PNG')
        return output.getvalue()

    except Exception:
        # Return original if preprocessing fails
        return image_bytes