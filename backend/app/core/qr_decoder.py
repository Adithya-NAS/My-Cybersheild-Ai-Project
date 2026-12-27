"""
QR Code Decoder - Decodes QR codes from images using pyzbar.
"""
import asyncio
from typing import Optional

import numpy as np
from PIL import Image
from pyzbar import pyzbar
from pyzbar.pyzbar import ZBarSymbol


async def decode_qr_code(image_bytes: bytes) -> str:
    """
    Decode QR code from image bytes with multi-pass preprocessing.

    Tries multiple preprocessing passes to handle branded QR codes
    (PhonePe, Paytm, Google Pay, etc.) that may have logos in the center
    or non-standard styling.

    Args:
        image_bytes: Raw image bytes

    Returns:
        Decoded QR code data as string

    Raises:
        ValueError: If no QR code found or decoding fails
    """
    from io import BytesIO
    from PIL import Image, ImageEnhance, ImageFilter

    # Multi-pass preprocessing variants
    def generate_variants(img):
        variants = []
        # Original
        variants.append(img.copy())
        # Grayscale
        variants.append(img.convert('L').convert('RGB'))
        # High contrast
        enh = ImageEnhance.Contrast(img)
        variants.append(enh.enhance(2.5).convert('RGB'))
        # Sharpened
        enh = ImageEnhance.Sharpness(img)
        variants.append(enh.enhance(3.0).convert('RGB'))
        # Upscaled 2x
        w, h = img.size
        variants.append(img.resize((w*2, h*2), Image.Resampling.LANCZOS))
        # Center-crop (remove logo area) - crop 10% from center
        w, h = img.size
        crop = img.crop((int(w*0.05), int(h*0.05), int(w*0.95), int(h*0.95)))
        variants.append(crop.resize((w, h), Image.Resampling.LANCZOS))
        return variants

    try:
        image = Image.open(BytesIO(image_bytes))
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Resize small images
        if image.width < 400 or image.height < 400:
            ratio = max(400 / image.width, 400 / image.height)
            image = image.resize((int(image.width * ratio), int(image.height * ratio)), Image.Resampling.LANCZOS)

        loop = asyncio.get_event_loop()

        # Try each variant
        for variant in generate_variants(image):
            arr = np.array(variant)
            decoded = await loop.run_in_executor(
                None, lambda a=arr: pyzbar.decode(a, symbols=[ZBarSymbol.QRCODE])
            )
            if not decoded:
                decoded = await loop.run_in_executor(None, lambda a=arr: pyzbar.decode(a))
            if decoded:
                qr_data = decoded[0].data.decode('utf-8', errors='ignore')
                return qr_data.strip()

        # Try OpenCV QRCodeDetector as fallback
        try:
            import cv2
            img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            detector = cv2.QRCodeDetector()
            data, _, _ = detector.detectAndDecode(img_cv)
            if data:
                return data.strip()
            # Try with preprocessing
            gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            data, _, _ = detector.detectAndDecode(thresh)
            if data:
                return data.strip()
        except Exception:
            pass

        raise ValueError("No QR code found in image")

    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Failed to decode QR code: {str(e)}")


async def decode_multiple_qr_codes(image_bytes: bytes) -> list:
    """
    Decode all QR codes from image.

    Args:
        image_bytes: Raw image bytes

    Returns:
        List of decoded QR code data strings
    """
    try:
        from io import BytesIO
        image = Image.open(BytesIO(image_bytes))

        if image.mode != 'RGB':
            image = image.convert('RGB')

        image_np = np.array(image)

        loop = asyncio.get_event_loop()
        decoded_objects = await loop.run_in_executor(
            None,
            lambda: pyzbar.decode(image_np, symbols=[ZBarSymbol.QRCODE]),
        )

        results = []
        for obj in decoded_objects:
            try:
                data = obj.data.decode('utf-8', errors='ignore')
                results.append({
                    "data": data.strip(),
                    "type": obj.type,
                    "rect": {
                        "left": obj.rect.left,
                        "top": obj.rect.top,
                        "width": obj.rect.width,
                        "height": obj.rect.height,
                    },
                    "polygon": [(p.x, p.y) for p in obj.polygon] if obj.polygon else [],
                })
            except Exception:
                continue

        return results

    except Exception as e:
        raise ValueError(f"Failed to decode QR codes: {str(e)}")


def detect_qr_code_type(data: str) -> str:
    """
    Detect the type of QR code payload.

    Returns:
        'url', 'upi', 'text', 'contact', 'wifi', 'email', 'phone', 'sms', 'unknown'
    """
    data = data.strip()

    # URL
    if data.startswith(('http://', 'https://', 'ftp://')):
        return "url"

    # UPI
    if data.startswith('upi://'):
        return "upi"

    # Email
    if data.startswith('mailto:') or ('@' in data and '.' in data and ' ' not in data and len(data) < 100):
        if data.startswith('mailto:'):
            return "email"
        if data.count('@') == 1 and data.count('.') >= 1:
            return "email"

    # Phone
    if data.startswith('tel:') or (data.startswith('+') and data[1:].isdigit()):
        return "phone"

    # SMS
    if data.startswith('sms:') or data.startswith('smsto:'):
        return "sms"

    # WiFi
    if data.startswith('WIFI:'):
        return "wifi"

    # Contact (vCard)
    if data.startswith('BEGIN:VCARD'):
        return "contact"

    # Geo location
    if data.startswith('geo:'):
        return "geo"

    # Calendar event
    if data.startswith('BEGIN:VEVENT'):
        return "event"

    # Plain text
    return "text"


async def preprocess_image_for_qr(image_bytes: bytes) -> bytes:
    """
    Preprocess image to improve QR code detection.

    Applies:
    - Grayscale conversion
    - Contrast enhancement
    - Thresholding for better edge detection
    """
    try:
        from io import BytesIO
        from PIL import Image, ImageEnhance, ImageFilter

        image = Image.open(BytesIO(image_bytes))

        # Convert to RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Resize if too small (min 400px)
        if image.width < 400 or image.height < 400:
            ratio = max(400 / image.width, 400 / image.height)
            new_size = (int(image.width * ratio), int(image.height * ratio))
            image = image.resize(new_size, Image.Resampling.LANCZOS)

        # Enhance contrast
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(2.0)

        # Enhance sharpness
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(2.0)

        # Convert to grayscale
        image = image.convert('L')

        # Save to bytes
        output = BytesIO()
        image.save(output, format='PNG')
        return output.getvalue()

    except Exception:
        return image_bytes