"""Visible layer: a tiled, rotated text pattern that adapts its colour to the image underneath."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

FONT_CANDIDATES = ("arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf")
MIN_FONT_PX = 12
COLOR_MODES = ("auto", "contrast", "black", "white")


@dataclass(frozen=True)
class VisibleSettings:
    enabled: bool = True
    text: str = "© GhostJumper"
    opacity: float = 0.08
    size: float = 0.045  # font size as a fraction of the image's short side
    angle: float = 30.0  # degrees, counter-clockwise
    spacing: float = 1.0
    color: str = "auto"  # auto, contrast, black, white or any CSS colour such as #ff8800
    font: str | None = None

    def validate(self) -> None:
        if self.enabled and not self.text.strip():
            raise ValueError("Visible text is empty")
        if len(self.text) > 200:
            raise ValueError("Visible text is limited to 200 characters")
        for name, low, high in (
            ("opacity", 0.01, 1.0),
            ("size", 0.01, 0.5),
            ("angle", -90, 90),
            ("spacing", 0.2, 5.0),
        ):
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
        if self.color not in COLOR_MODES:
            ImageColor.getrgb(self.color)


@lru_cache(maxsize=32)
def _load_font(name: str | None, px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if name:
        return ImageFont.truetype(name, px)
    for candidate in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, px)
        except OSError:
            continue
    return ImageFont.load_default(px)


def font_px(size: tuple[int, int], settings: VisibleSettings) -> int:
    return max(MIN_FONT_PX, round(min(size) * settings.size))


def text_mask(size: tuple[int, int], settings: VisibleSettings) -> np.ndarray:
    """Coverage of the text pattern as float32 in 0..1, shaped (height, width)."""
    width, height = size
    px = font_px(size, settings)
    font = _load_font(settings.font, px)
    left, top, right, bottom = font.getbbox(settings.text)
    text_w, text_h = right - left, bottom - top
    step_x = max(1, round(text_w + px * 1.6 * settings.spacing))
    step_y = max(1, round(text_h + px * 1.5 * settings.spacing))

    diagonal = math.ceil(math.hypot(width, height)) + 2
    canvas = Image.new("L", (diagonal, diagonal))
    draw = ImageDraw.Draw(canvas)
    for row, y in enumerate(range(-text_h, diagonal, step_y)):
        offset = (step_x // 2) if row % 2 else 0
        for x in range(-offset, diagonal, step_x):
            draw.text((x - left, y - top), settings.text, fill=255, font=font)

    rotated = canvas.rotate(settings.angle, resample=Image.Resampling.BICUBIC)
    x0, y0 = (diagonal - width) // 2, (diagonal - height) // 2
    cropped = rotated.crop((x0, y0, x0 + width, y0 + height))
    return np.asarray(cropped, dtype=np.float32) / 255.0


def _most_different_color(background: np.ndarray) -> np.ndarray:
    corners = np.array([[r, g, b] for r in (0, 1) for g in (0, 1) for b in (0, 1)], np.float32)
    corners_lab = cv2.cvtColor(corners[None], cv2.COLOR_RGB2LAB)[0]
    height, width = background.shape[:2]
    scale = min(1.0, 512 / max(height, width))
    small = cv2.resize(background, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    distance = np.linalg.norm(lab[:, :, None, :] - corners_lab[None, None], axis=-1)
    best = distance.argmax(axis=-1).astype(np.uint8)
    return corners[cv2.resize(best, (width, height), interpolation=cv2.INTER_NEAREST)]


def _overlay(image: np.ndarray, px: int, settings: VisibleSettings) -> tuple[np.ndarray, np.ndarray]:
    """Text colour and opacity for every pixel, as if text covered the whole float image."""
    background = cv2.GaussianBlur(image, (0, 0), px * 0.35)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray_mean = cv2.GaussianBlur(gray, (0, 0), px * 0.35)
    texture = np.sqrt(np.maximum(cv2.GaussianBlur(gray**2, (0, 0), px * 0.35) - gray_mean**2, 0))

    if settings.color == "auto":
        color = np.where(gray_mean[..., None] < 0.5, 1.0, 0.0).astype(np.float32)
    elif settings.color == "contrast":
        color = _most_different_color(background)
    else:
        color = np.broadcast_to(np.array(ImageColor.getrgb(settings.color)[:3], np.float32) / 255.0, image.shape)

    alpha = np.full_like(gray, settings.opacity)
    if settings.color in ("auto", "contrast"):
        # Mid-tones offer less headroom and busy texture hides text, so both get more opacity.
        headroom = np.maximum(np.abs(np.where(gray_mean < 0.5, 1.0, 0.0) - gray_mean), 0.5)
        alpha *= np.clip(0.85 / headroom * (1.0 + 3.0 * texture), 0.8, 2.5)
    return color, np.minimum(alpha, 1.0)


def apply_visible(rgb: np.ndarray, settings: VisibleSettings) -> np.ndarray:
    """Blend the text pattern into an RGB uint8 image."""
    if not settings.enabled:
        return rgb.copy()
    settings.validate()
    size = (rgb.shape[1], rgb.shape[0])
    image = rgb.astype(np.float32) / 255.0
    color, alpha = _overlay(image, font_px(size, settings), settings)
    blended = image + (alpha * text_mask(size, settings))[..., None] * (color - image)
    return np.clip(np.rint(blended * 255.0), 0, 255).astype(np.uint8)


def luma_effect(rgb: np.ndarray, settings: VisibleSettings) -> np.ndarray:
    """Brightness change that text would cause at each pixel."""
    image = rgb.astype(np.float32) / 255.0
    color, alpha = _overlay(image, font_px((rgb.shape[1], rgb.shape[0]), settings), settings)
    change = (alpha[..., None] * (color - image)).astype(np.float32)
    return cv2.cvtColor(change, cv2.COLOR_RGB2GRAY) * 255.0
