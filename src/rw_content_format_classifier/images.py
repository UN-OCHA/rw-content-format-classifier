"""Image loading shared by training, evaluation and inference.

Every image is converted to plain RGB before any processing. The PNG mode
(palette, RGB or RGBA) differs between API previews and PDF renders, so keeping it
would let the model learn the source (see the G0 renderer check). API RGBA images
all have alpha 255, so dropping alpha does not change the pixels.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from rw_content_format_classifier.config import IMAGE_SIZE, LETTERBOX_FILL


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def letterbox(
    im: Image.Image, size: int = IMAGE_SIZE, fill: tuple[int, int, int] = LETTERBOX_FILL
) -> Image.Image:
    """Scale to fit inside a size x size square and pad the rest with `fill`."""
    w, h = im.size
    scale = min(size / w, size / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = im.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas
