import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from enduringmark.engines import pick_device
from enduringmark.imaging import ImageError, load_image
from enduringmark.payload import match_pixelseal, new_id, pixelseal_bits, read_trustmark_bits, trustmark_bits
from enduringmark.pipeline import Settings
from enduringmark.store import Store
from enduringmark.visible import VisibleSettings, apply_visible, font_px
from enduringmark.web import create_app

KEY = b"k" * 32


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def test_trustmark_payload_rejects_changes_and_other_keys():
    image_id = new_id()
    bits = trustmark_bits(KEY, image_id)
    assert read_trustmark_bits(KEY, bits) == image_id
    tampered = bits[:-1] + ("0" if bits[-1] == "1" else "1")
    assert read_trustmark_bits(KEY, tampered) is None
    accepted = sum(read_trustmark_bits(b"x" * 32, trustmark_bits(KEY, i)) is not None for i in range(1, 2001))
    assert accepted < 30  # 8-bit tag: about 1 in 256


def test_pixelseal_match_survives_bit_errors_but_not_other_keys():
    rng = np.random.default_rng(0)
    ids = list(range(1, 501))
    logits = pixelseal_bits(KEY, 123) * 2 - 1
    logits[rng.choice(256, 51, replace=False)] *= -1  # 20% of bits wrong
    match = match_pixelseal(KEY, logits, ids)
    assert match.accepted and match.image_id == 123
    assert not match_pixelseal(b"x" * 32, logits, ids).accepted
    assert not any(match_pixelseal(KEY, rng.normal(size=256), ids).accepted for _ in range(200))


@pytest.mark.parametrize("level", [0, 90, 127, 160, 255])
@pytest.mark.parametrize("color", ["auto", "contrast"])
def test_visible_text_contrasts_with_any_background(level, color):
    image = np.full((300, 400, 3), level, np.uint8)
    change = np.abs(apply_visible(image, VisibleSettings(color=color)).astype(int) - image).max()
    assert 15 <= change <= 60


def test_visible_text_scales_with_resolution():
    settings = VisibleSettings()
    assert font_px((8000, 6000), settings) == 5 * font_px((1600, 1200), settings)
    assert font_px((160, 120), settings) >= 12


def test_load_image_keeps_transparency_and_applies_orientation():
    rgba = Image.new("RGBA", (100, 80), (255, 0, 0, 128))
    assert load_image(png(rgba)).alpha.max() == 128

    exif = Image.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    Image.new("RGB", (100, 80)).save(buffer, "JPEG", exif=exif)
    assert load_image(buffer.getvalue()).size == (80, 100)

    grey16 = Image.fromarray(np.full((80, 80), 32896, np.uint16))
    assert load_image(png(grey16)).rgb.max() == 128


def test_load_image_rejects_bad_files():
    for data in (b"not an image", png(Image.new("RGB", (20, 20)))):
        with pytest.raises(ImageError):
            load_image(data)


def test_store_refuses_new_key_for_existing_database(tmp_path):
    store = Store(tmp_path)
    assert Store(tmp_path).key == store.key
    (tmp_path / "secret.key").unlink()
    with pytest.raises(RuntimeError, match="Restore the key"):
        Store(tmp_path)


def test_home_override_keeps_existing_key(tmp_path, monkeypatch):
    key = Store(tmp_path).key
    monkeypatch.delenv("ENDURINGMARK_HOME", raising=False)
    monkeypatch.setenv("WATERMARK_HOME", str(tmp_path))
    assert Store().key == key

    monkeypatch.setenv("ENDURINGMARK_HOME", str(tmp_path))
    monkeypatch.setenv("WATERMARK_HOME", str(tmp_path / "other"))
    assert Store().key == key
    assert not (tmp_path / "other").exists()


def test_device_override_takes_precedence_over_legacy_setting(monkeypatch):
    monkeypatch.delenv("ENDURINGMARK_DEVICE", raising=False)
    monkeypatch.setenv("WATERMARK_DEVICE", "cuda:1")
    assert str(pick_device()) == "cuda:1"
    monkeypatch.setenv("ENDURINGMARK_DEVICE", "cpu")
    assert str(pick_device()) == "cpu"


def test_settings_reject_invalid_values():
    for bad in ({"visible": {"opacity": 0}}, {"visible": {"color": "nope"}}, {"pixelseal": 99}):
        with pytest.raises(ValueError):
            Settings.from_dict(bad)


def test_web_blocks_other_sites_and_path_traversal(tmp_path):
    client = TestClient(create_app(Store(tmp_path / "data"), output=tmp_path / "out"))
    files = {"file": ("a.png", png(Image.new("RGB", (100, 100))), "image/png")}
    assert client.post("/api/preview-image", files=files).status_code == 403
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/api/output/..%5Cdata%5Csecret.key").status_code == 404

    headers = {"X-Watermark": "1"}
    token = client.post("/api/preview-image", files=files, headers=headers).json()["token"]
    ok = client.post("/api/preview", data={"token": token, "settings": "{}"}, headers=headers)
    assert ok.status_code == 200 and ok.headers["content-type"] == "image/jpeg"
    bad = client.post("/api/preview", data={"token": token, "settings": '{"pixelseal": 99}'}, headers=headers)
    assert bad.status_code == 422


def test_web_delete_removes_only_the_selected_copy_and_reference(tmp_path):
    store = Store(tmp_path / "data")
    for recipient in ("Anna", "Ben"):
        store.add(source_name="photo.jpg", source_sha256="same-source", recipient=recipient, note="",
                  size=(100, 100), settings={}, reference=b"reference")
    client = TestClient(create_app(store, output=tmp_path / "out"))
    selected, other = client.get("/api/records").json()
    path = f"/api/records/{selected['image_id']}"
    reference = f"/api/reference/{selected['image_id']}"
    headers = {"X-Watermark": "1"}

    assert client.delete(path).status_code == 403
    assert client.delete("/api/records/not-an-id", headers=headers).status_code == 422
    assert client.get(reference).content == b"reference"

    assert client.delete(path, headers=headers).status_code == 204
    assert client.get("/api/records").json() == [other]
    assert client.get(reference).status_code == 404
    assert client.get(f"/api/reference/{other['image_id']}").content == b"reference"
    assert client.delete(path, headers=headers).status_code == 404
