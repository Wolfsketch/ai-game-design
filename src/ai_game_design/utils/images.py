"""images.py — Image utilities: normalization, loading, format conversion."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

log = logging.getLogger(__name__)


def normalize_asset_image(
    file_bytes: bytes,
    canvas_size: int = 512,
    padding_fraction: float = 0.08,
) -> Tuple[bytes, Dict[str, Any]]:
    """Auto-crop transparent or white borders, center the object, scale to canvas.

    Returns (normalized_png_bytes, info_dict).
    Falls back to original bytes on any error (Pillow absent, corrupt image).

    info_dict keys:
        canvas_size, padding_fraction, had_alpha, crop_box,
        original_size, normalized (bool)
    """
    info: Dict[str, Any] = {
        "canvas_size": canvas_size,
        "padding_fraction": padding_fraction,
        "had_alpha": False,
        "crop_box": None,
        "original_size": None,
        "normalized": False,
    }
    try:
        import io as _io
        from PIL import Image  # type: ignore[import]

        img = Image.open(_io.BytesIO(file_bytes)).convert("RGBA")
        info["original_size"] = list(img.size)
        info["had_alpha"] = True

        # Prefer alpha-based crop; fall back to brightness threshold for solid images.
        alpha = img.split()[3]
        bbox = alpha.getbbox()
        if bbox is None:
            gray = img.convert("L")
            pixels = gray.tobytes()
            w, h = gray.size
            min_x, min_y, max_x, max_y = w, h, 0, 0
            for idx, pv in enumerate(pixels):
                if pv < 240:
                    x, y = idx % w, idx // w
                    if x < min_x: min_x = x
                    if y < min_y: min_y = y
                    if x > max_x: max_x = x
                    if y > max_y: max_y = y
            bbox = (min_x, min_y, max_x + 1, max_y + 1) if max_x > min_x else (0, 0, img.width, img.height)

        info["crop_box"] = list(bbox)
        cropped = img.crop(bbox)

        pad = int(canvas_size * padding_fraction)
        inner = canvas_size - 2 * pad
        cw, ch = cropped.size
        scale = inner / max(cw, ch)
        new_w, new_h = max(1, int(cw * scale)), max(1, int(ch * scale))
        resized = cropped.resize((new_w, new_h), Image.LANCZOS)

        canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
        canvas.paste(resized, ((canvas_size - new_w) // 2, (canvas_size - new_h) // 2), resized)

        buf = _io.BytesIO()
        canvas.save(buf, format="PNG")
        info["normalized"] = True
        return buf.getvalue(), info

    except Exception as exc:
        log.warning("normalize_asset_image failed (%s) — returning original bytes", exc)
        return file_bytes, info


def try_load_image(path: Path):  # type: ignore[return]
    """Open a PIL Image from *path*; return None on any failure."""
    try:
        from PIL import Image  # type: ignore[import]
        return Image.open(path)
    except Exception as exc:
        log.warning("Image load failed %s: %s", path, exc)
        return None


def image_to_png_bytes(pil_image) -> bytes:  # type: ignore[type-arg]
    """Convert a PIL Image to PNG bytes."""
    import io
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return buf.getvalue()


def bytes_to_pil(image_bytes: bytes):  # type: ignore[return]
    """Convert raw image bytes to a PIL Image (RGB)."""
    import io
    from PIL import Image  # type: ignore[import]
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def apply_canny(image_bytes: bytes, low_threshold: int = 100, high_threshold: int = 200) -> Optional[bytes]:
    """Apply Canny edge detection to image bytes.  Returns PNG bytes or None."""
    try:
        import numpy as np  # type: ignore[import]
        from PIL import Image  # type: ignore[import]
        import io
        img = Image.open(io.BytesIO(image_bytes)).convert("L")
        arr = np.array(img, dtype=np.uint8)
        try:
            import cv2  # type: ignore[import]
            edges = cv2.Canny(arr, low_threshold, high_threshold)
            edge_img = Image.fromarray(edges).convert("RGB")
        except ImportError:
            # cv2 not available — very basic gradient threshold fallback
            from PIL import ImageFilter
            edge_img = Image.open(io.BytesIO(image_bytes)).convert("L").filter(ImageFilter.FIND_EDGES).convert("RGB")
        buf = io.BytesIO()
        edge_img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception as exc:
        log.warning("apply_canny failed: %s", exc)
        return None
