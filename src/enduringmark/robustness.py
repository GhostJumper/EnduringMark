"""Edits a marked image in typical ways and checks which watermarks survive."""

from __future__ import annotations

import io
import tempfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .engines import Engines
from .imaging import encode_image, load_image
from .pipeline import Report, Settings, Watermarker
from .store import Store


def _recode(image: Image.Image, fmt: str, **options) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, fmt, **options)
    return Image.open(buffer).convert("RGB")


def _scale(image: Image.Image, fx: float, fy: float | None = None,
           method: Image.Resampling = Image.Resampling.LANCZOS) -> Image.Image:
    fy = fx if fy is None else fy
    return image.resize((max(1, round(image.width * fx)), max(1, round(image.height * fy))), method)


def _crop(image: Image.Image, keep: float, x: float = 0.5, y: float = 0.5) -> Image.Image:
    width, height = round(image.width * keep), round(image.height * keep)
    left, top = round((image.width - width) * x), round((image.height - height) * y)
    return image.crop((left, top, left + width, top + height))


def _square(image: Image.Image) -> Image.Image:
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((left, top, left + side, top + side))


def _noise(image: Image.Image) -> Image.Image:
    values = np.asarray(image, np.float32) + np.random.default_rng(0).normal(0, 8, (image.height, image.width, 3))
    return Image.fromarray(np.clip(values, 0, 255).astype(np.uint8))


def _screenshot(image: Image.Image) -> Image.Image:
    small = _scale(image, 0.6, method=Image.Resampling.BILINEAR)
    page = Image.new("RGB", (round(small.width * 1.3), round(small.height * 1.3)), (245, 245, 245))
    page.paste(small, ((page.width - small.width) // 2, (page.height - small.height) // 2))
    return page


R = Image.Resampling
ATTACKS: dict[str, tuple[str, Callable[[Image.Image], Image.Image]]] = {
    "No change": ("Baseline", lambda i: i),
    "Crop to 90%": ("Crop", lambda i: _crop(i, 0.9)),
    "Crop to 70%": ("Crop", lambda i: _crop(i, 0.7)),
    "Crop to 70%, corner": ("Crop", lambda i: _crop(i, 0.7, 0, 1)),
    "Crop to 50%": ("Crop", lambda i: _crop(i, 0.5)),
    "Crop to 35%": ("Crop", lambda i: _crop(i, 0.35)),
    "Crop to 25%": ("Crop", lambda i: _crop(i, 0.25)),
    "Square crop": ("Crop", _square),
    "Resize to 50%": ("Resize", lambda i: _scale(i, 0.5)),
    "Resize to 25%": ("Resize", lambda i: _scale(i, 0.25)),
    "Enlarge to 200%": ("Resize", lambda i: _scale(i, 2)),
    "Stretch 100% x 75%": ("Resize", lambda i: _scale(i, 1, 0.75)),
    "Resample nearest, 40% and back": ("Resample", lambda i: _scale(i, 0.4, method=R.NEAREST).resize(i.size, R.NEAREST)),
    "Resample bilinear, 33% and back": ("Resample", lambda i: _scale(i, 0.33, method=R.BILINEAR).resize(i.size, R.BILINEAR)),
    "JPEG quality 75": ("Convert", lambda i: _recode(i, "JPEG", quality=75)),
    "JPEG quality 40": ("Convert", lambda i: _recode(i, "JPEG", quality=40)),
    "JPEG quality 20": ("Convert", lambda i: _recode(i, "JPEG", quality=20)),
    "WebP quality 50": ("Convert", lambda i: _recode(i, "WEBP", quality=50)),
    "AVIF quality 40": ("Convert", lambda i: _recode(i, "AVIF", quality=40)),
    "GIF, 256 colours": ("Convert", lambda i: _recode(i.quantize(256), "GIF")),
    "PNG > WebP > JPEG chain": ("Convert", lambda i: _recode(_recode(_recode(i, "PNG"), "WEBP", quality=70), "JPEG", quality=70)),
    "Rotate 5 degrees": ("Geometry", lambda i: i.rotate(5, R.BICUBIC, expand=True)),
    "Rotate 90 degrees": ("Geometry", lambda i: i.transpose(Image.Transpose.ROTATE_90)),
    "Mirror": ("Geometry", lambda i: i.transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
    "Brightness +30%": ("Colour", lambda i: ImageEnhance.Brightness(i).enhance(1.3)),
    "Greyscale": ("Colour", lambda i: i.convert("L").convert("RGB")),
    "Blur": ("Colour", lambda i: i.filter(ImageFilter.GaussianBlur(2))),
    "Noise": ("Colour", _noise),
    "Screenshot with border": ("Combined", _screenshot),
    "Crop 70% + resize 50% + JPEG 50": ("Combined", lambda i: _recode(_scale(_crop(i, 0.7), 0.5), "JPEG", quality=50)),
    "Crop 50% + resize 50% + JPEG 40": ("Combined", lambda i: _recode(_scale(_crop(i, 0.5), 0.5), "JPEG", quality=40)),
}


@dataclass
class Outcome:
    image: str
    group: str
    attack: str
    report: Report
    correct: bool
    wrong_id: bool


def attack_image(rgb: np.ndarray, attack: str) -> bytes:
    edited = ATTACKS[attack][1](Image.fromarray(rgb))
    return encode_image(np.asarray(edited), "png")


def run(images: Iterable[tuple[str, bytes]], settings: Settings, engines: Engines) -> Iterator[Outcome]:
    """Uses a temporary database, so tests never touch the real one."""
    with tempfile.TemporaryDirectory(prefix="enduringmark-test-") as folder:
        marker = Watermarker(Store(Path(folder)), engines)
        protected = [(name, marker.protect(data, settings, name=name)) for name, data in images]
        for name, result in protected:
            rgb = load_image(result.data).rgb
            for attack, (group, _) in ATTACKS.items():
                report = marker.verify(attack_image(rgb, attack))
                read = [r.image_id for r in (report.trustmark, report.pixelseal, report.comparison) if r.found]
                yield Outcome(name, group, attack, report,
                              correct=result.image_id in read,
                              wrong_id=any(i != result.image_id for i in read))


def summarize(outcomes: list[Outcome]) -> list[dict]:
    rows = []
    for attack, (group, _) in ATTACKS.items():
        items = [o.report for o in outcomes if o.attack == attack]
        if not items:
            continue
        rows.append({
            "group": group,
            "attack": attack,
            "images": len(items),
            "confirmed": sum(o.correct for o in outcomes if o.attack == attack),
            "trustmark_direct": sum(r.trustmark.found and not r.trustmark.aligned for r in items),
            "trustmark": sum(r.trustmark.found for r in items),
            "pixelseal_direct": sum(r.pixelseal.found and not r.pixelseal.aligned for r in items),
            "pixelseal": sum(r.pixelseal.found for r in items),
            "comparison": sum(r.comparison.found for r in items),
            "visible": sum(r.visible.confirmed for r in items),
            "readable": sum(r.visible.readable for r in items),
            "wrong_id": sum(o.wrong_id for o in outcomes if o.attack == attack),
        })
    return rows


def to_markdown(rows: list[dict]) -> str:
    lines = [
        "| Type | Edit | ID confirmed | TrustMark alone / with reference | PixelSeal alone / with reference "
        "| Copy comparison | Visible text confirmed | Text large enough to read |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        n = r["images"]
        lines.append(
            f"| {r['group']} | {r['attack']} | {r['confirmed']}/{n} | {r['trustmark_direct']}/{n} / {r['trustmark']}/{n} "
            f"| {r['pixelseal_direct']}/{n} / {r['pixelseal']}/{n} | {r['comparison']}/{n} | {r['visible']}/{n} | {r['readable']}/{n} |"
        )
    return "\n".join(lines)
