"""Reading an uploaded photo: shared by the disease and pest endpoints."""

import io

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
# Refuse absurd dimensions before decoding them into memory.
MAX_PIXELS = 40_000_000


def read_image(file: UploadFile) -> Image.Image:
    """The upload as an upright RGB image, or a 4xx the caller can show."""
    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded file is empty")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The photo is too large (8 MB at most)")
    try:
        image = Image.open(io.BytesIO(raw))
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(status_code=413, detail="The photo has too many pixels")
        # Phone photos store their rotation in EXIF; the models need them upright.
        return ImageOps.exif_transpose(image).convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a readable image") from exc
