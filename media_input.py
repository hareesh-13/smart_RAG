"""Validate uploads and normalize still images for the existing PDF page pipeline."""
from io import BytesIO

import pymupdf
from PIL import Image, ImageOps

FORMATS = {"png": "PNG", "jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP"}


def image_pdf(raw: bytes, extension: str) -> bytes:
    try:
        with Image.open(BytesIO(raw), formats=[FORMATS[extension]]) as source:
            if source.width * source.height > 24_000_000 or getattr(source, "is_animated", False):
                raise ValueError("Use a still image of up to 24 megapixels.")
            source.thumbnail((2400, 2400))
            image = ImageOps.exif_transpose(source).convert("RGBA")
            rgb = Image.new("RGB", image.size, "white")
            rgb.paste(image, mask=image.getchannel("A"))
            buffer = BytesIO()
            rgb.save(buffer, format="PNG")
            with pymupdf.open(stream=buffer.getvalue(), filetype="png") as doc:
                return doc.convert_to_pdf()
    except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("Invalid or oversized image. Check the file type and size.") from exc
