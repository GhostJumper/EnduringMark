"""Reading and writing image files."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pillow_heif
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

pillow_heif.register_heif_opener()

INPUT_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".gif", ".heic", ".heif", ".avif"}
OUTPUT_FORMATS = {"jpeg": ".jpg", "png": ".png", "webp": ".webp"}
MIN_SIDE = 64


class ImageError(ValueError):
    pass


@dataclass
class LoadedImage:
    rgb: np.ndarray
    alpha: np.ndarray | None
    icc_profile: bytes | None
    format: str

    @property
    def size(self) -> tuple[int, int]:
        return self.rgb.shape[1], self.rgb.shape[0]


def _to_srgb(image: Image.Image, icc: bytes) -> Image.Image:
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        return ImageCms.profileToProfile(image, source, ImageCms.createProfile("sRGB"), outputMode="RGB")
    except (ImageCms.PyCMSError, OSError):
        return image.convert("RGB")


def load_image(data: bytes) -> LoadedImage:
    try:
        image = Image.open(io.BytesIO(data))
        if getattr(image, "is_animated", False):
            raise ImageError("Animated images are not supported")
        source_format = (image.format or "").lower()
        icc = image.info.get("icc_profile")
        image = ImageOps.exif_transpose(image)
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ImageError(f"This file cannot be read as an image: {error}") from error

    if min(image.size) < MIN_SIDE:
        raise ImageError(f"The image is too small (at least {MIN_SIDE} px per side)")
    if image.mode.startswith("I") or image.mode == "F":
        values = np.asarray(image).astype(np.float64)
        if values.max() > 255:
            values /= 257
        image = Image.fromarray(np.clip(values, 0, 255).astype(np.uint8))
        icc = None
    alpha = None
    if image.has_transparency_data:
        image = image.convert("RGBA")
        alpha = np.asarray(image.getchannel("A"))
        if alpha.min() == 255:
            alpha = None
    if image.mode == "CMYK" and icc:
        image, icc = _to_srgb(image, icc), None
    elif image.mode not in ("RGB", "RGBA", "P"):
        icc = None
    return LoadedImage(np.asarray(image.convert("RGB")), alpha, icc, source_format)


def output_format(requested: str, source_format: str) -> str:
    if requested == "keep":
        return source_format if source_format in OUTPUT_FORMATS else "png"
    if requested not in OUTPUT_FORMATS:
        raise ValueError(f"Unknown output format: {requested}")
    return requested


def flatten(image: LoadedImage) -> LoadedImage:
    """Put a transparent image on a white background, for formats without transparency."""
    if image.alpha is None:
        return image
    alpha = image.alpha[..., None].astype(np.float32) / 255
    rgb = np.rint(image.rgb * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return LoadedImage(rgb, None, image.icc_profile, image.format)


def encode_image(rgb: np.ndarray, fmt: str, quality: int = 95, alpha: np.ndarray | None = None,
                 icc_profile: bytes | None = None) -> bytes:
    image = Image.fromarray(rgb)
    if alpha is not None and fmt != "jpeg":
        image.putalpha(Image.fromarray(alpha))
    options: dict = {"icc_profile": icc_profile} if icc_profile else {}
    if fmt == "jpeg":
        options |= {"quality": quality, "subsampling": 0, "optimize": True}
    elif fmt == "webp":
        options |= {"quality": quality, "method": 4}
    buffer = io.BytesIO()
    image.save(buffer, fmt.upper(), **options)
    return buffer.getvalue()
