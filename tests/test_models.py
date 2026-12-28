"""End-to-end checks with the real models, on a generated picture."""

import io
from dataclasses import replace

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from enduringmark.align import Suspect
from enduringmark.engines import Engines
from enduringmark.imaging import encode_image, load_image
from enduringmark.pipeline import Settings, Watermarker
from enduringmark.robustness import attack_image
from enduringmark.store import Store
from enduringmark.visible import VisibleSettings

pytestmark = pytest.mark.models


def picture(seed: int) -> bytes:
    """Cloud-like noise at many scales plus shapes, which behaves like a detailed photo."""
    rng = np.random.default_rng(seed)
    image = np.full((900, 1200, 3), 120, np.float32)
    for cells in (4, 8, 16, 32, 64, 128, 256):
        layer = rng.normal(0, 90 / cells**0.45, (cells * 3 // 4, cells, 3)).astype(np.float32)
        image += cv2.resize(layer, (1200, 900), interpolation=cv2.INTER_CUBIC)
    canvas = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    for _ in range(80):
        x, y, w, h = (int(v) for v in rng.integers((0, 0, 8, 8), (1200, 900, 60, 60)))
        draw.rectangle((x, y, x + w, y + h), fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    return encode_image(np.asarray(canvas), "png")


@pytest.fixture(scope="module")
def engines():
    return Engines()


@pytest.fixture
def marker(engines, tmp_path):
    return Watermarker(Store(tmp_path), engines)


def test_each_recipient_is_traced_after_edits(marker):
    source = picture(1)
    copies = {name: marker.protect(source, Settings(), recipient=name) for name in ("Anna", "Ben")}
    for name, copy in copies.items():
        assert not copy.warnings
        rgb = load_image(copy.data).rgb
        for attack in ("No change", "Resize to 25%", "JPEG quality 40", "Crop to 50%", "Crop to 25%", "Mirror"):
            report = marker.verify(attack_image(rgb, attack))
            assert report.found, attack
            assert report.record.recipient == name, attack
            assert not report.conflict, attack


def test_unmarked_and_foreign_images_are_not_claimed(marker, engines, tmp_path):
    source = picture(2)
    marker.protect(source, Settings())
    rgb = load_image(source).rgb
    for attack in ("No change", "JPEG quality 40", "Crop to 50%", "Blur"):
        assert not marker.verify(attack_image(rgb, attack)).found, attack

    stranger = Watermarker(Store(tmp_path / "stranger"), engines)
    assert not marker.verify(stranger.protect(source, Settings()).data).found


def test_missing_visible_text_is_not_confirmed(marker):
    source = picture(3)
    with_text = marker.protect(source, Settings())
    assert marker.verify(with_text.data).visible.confirmed

    hidden = replace(Settings(), visible=VisibleSettings(enabled=False))
    without_text = marker.protect(source, hidden)
    # Pretend the text had been applied, as if someone removed it later.
    record = marker.store.get(without_text.image_id)
    record.settings["visible"] = marker.store.get(with_text.image_id).settings["visible"]
    for attack in ("No change", "Blur", "Crop to 35%"):
        suspect = Suspect(load_image(attack_image(load_image(without_text.data).rgb, attack)).rgb)
        aligned = marker._align(suspect, without_text.image_id)
        assert aligned and not marker._check_visible(record, aligned[1]).confirmed, attack


def test_transparency_is_kept(marker):
    image = Image.open(io.BytesIO(picture(4))).convert("RGBA")
    alpha = np.full((900, 1200), 255, np.uint8)
    alpha[:300] = 0
    image.putalpha(Image.fromarray(alpha))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    result = marker.protect(buffer.getvalue(), Settings())
    assert np.array_equal(load_image(result.data).alpha, alpha)
