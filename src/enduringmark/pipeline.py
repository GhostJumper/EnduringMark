"""Protecting images and verifying suspects."""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
from scipy import stats

from .align import (
    PATTERN_Z_THRESHOLD, Aligned, Aligner, Suspect, high_pass, luma_difference, make_reference, visible_pattern_score,
)
from .engines import Engines
from .imaging import LoadedImage, encode_image, flatten, load_image, output_format
from .payload import format_id, match_pixelseal, pixelseal_bits, read_trustmark_bits, trustmark_bits
from .store import Record, Store
from .visible import VisibleSettings, apply_visible, font_px

READABLE_FONT_PX = 9
MAX_REFERENCES = 300
DECOYS = 48
MAX_SIMULATION_SIDE = 4096
MAX_COMPARISON_FALSE_POSITIVE = 1e-5


@dataclass(frozen=True)
class Settings:
    visible: VisibleSettings = field(default_factory=VisibleSettings)
    trustmark: float = 1.0  # strength, 0 turns the layer off
    pixelseal: float = 1.5  # strength, 0 turns the layer off
    format: str = "keep"
    quality: int = 95

    def validate(self) -> None:
        self.visible.validate()
        for name in ("trustmark", "pixelseal"):
            if not 0 <= getattr(self, name) <= 4:
                raise ValueError(f"{name} strength must be between 0 and 4")
        if not 50 <= self.quality <= 100:
            raise ValueError("quality must be between 50 and 100")
        if not (self.visible.enabled or self.trustmark or self.pixelseal):
            raise ValueError("All watermark layers are turned off")

    @classmethod
    def from_dict(cls, data: dict) -> Settings:
        data = dict(data)
        settings = cls(visible=VisibleSettings(**data.pop("visible", {})), **data)
        settings.validate()
        return settings


@dataclass
class LayerResult:
    found: bool = False
    image_id: int | None = None
    aligned: bool = False  # needed the stored reference
    bit_accuracy: float | None = None
    false_positive: float | None = None


@dataclass
class VisibleResult:
    checked: bool = False
    confirmed: bool = False
    score: float | None = None
    text: str | None = None
    text_px: float | None = None
    readable: bool = False


@dataclass
class Report:
    image_id: int | None
    record: Record | None
    trustmark: LayerResult
    pixelseal: LayerResult
    comparison: LayerResult  # simulated copies, only tried when both marks are unreadable
    visible: VisibleResult
    conflict: bool = False

    @property
    def found(self) -> bool:
        return self.image_id is not None

    def to_dict(self) -> dict:
        data = asdict(self) | {"found": self.found}
        for part in (data, data["trustmark"], data["pixelseal"], data["comparison"],
                     data["record"] or {}):
            if part.get("image_id") is not None:
                part["image_id"] = format_id(part["image_id"])
        return data


@dataclass
class Protected:
    image_id: int
    data: bytes
    format: str
    psnr: float  # effect of the invisible layers only
    warnings: list[str]


class Watermarker:
    def __init__(self, store: Store, engines: Engines | None = None):
        self.store = store
        self.engines = engines or Engines()
        self.aligner = Aligner()
        self._decoys: tuple[tuple, list[np.ndarray]] | None = None

    def protect(self, data: bytes, settings: Settings, *, name: str = "", recipient: str = "", note: str = "") -> Protected:
        settings.validate()
        image = load_image(data)
        fmt = output_format(settings.format, image.format)
        warnings = []
        if fmt == "jpeg" and image.alpha is not None:
            image = flatten(image)
            warnings.append("JPEG has no transparency, so the background is now white.")
        if min(image.size) < 150:
            warnings.append("Under 150 px, invisible marks may be unreliable.")
        previous = self._read_direct(image.rgb)
        if previous[0].found or previous[1].found:
            warnings.append("This image already carried one of your watermarks. Use the original for best results.")

        image_id = self.store.add(
            source_name=name, source_sha256=hashlib.sha256(data).hexdigest(), recipient=recipient, note=note,
            size=image.size, settings=asdict(settings), reference=make_reference(image.rgb),
        )
        try:
            encoded, psnr = self._embed(image, image_id, settings, fmt)
        except BaseException:
            self.store.remove(image_id)
            raise
        trustmark, pixelseal = self._read_direct(load_image(encoded).rgb, [image_id])
        for label, strength, result in (
            ("TrustMark", settings.trustmark, trustmark), ("PixelSeal", settings.pixelseal, pixelseal),
        ):
            if strength and result.image_id != image_id:
                warnings.append(f"{label} could not be read back. Try a higher strength.")
        return Protected(image_id, encoded, fmt, psnr, warnings)

    def _embed(self, image: LoadedImage, image_id: int, settings: Settings, fmt: str) -> tuple[bytes, float]:
        visible = apply_visible(image.rgb, settings.visible)
        marked = visible
        with self.engines.lock:
            if settings.trustmark:
                marked = self.engines.trustmark.embed(
                    marked, trustmark_bits(self.store.key, image_id), settings.trustmark)
            if settings.pixelseal:
                marked = self.engines.pixelseal.embed(
                    marked, pixelseal_bits(self.store.key, image_id), settings.pixelseal)
        error = float(np.mean((marked.astype(np.float32) - visible) ** 2))
        psnr = 99.0 if error == 0 else 10 * float(np.log10(255**2 / error))
        return encode_image(marked, fmt, settings.quality, image.alpha, image.icc_profile), psnr

    def _read_trustmark(self, rgb: np.ndarray, turns: tuple[int, ...] = (0, 1, 2, 3)) -> int | None:
        with self.engines.lock:
            for turn in turns:
                bits = self.engines.trustmark.read(np.ascontiguousarray(np.rot90(rgb, turn)))
                image_id = read_trustmark_bits(self.store.key, bits) if bits else None
                if image_id is not None:
                    return image_id
        return None

    def _read_direct(self, rgb: np.ndarray, ids: list[int] | None = None) -> tuple[LayerResult, LayerResult]:
        trustmark = LayerResult(image_id=self._read_trustmark(rgb))
        trustmark.found = trustmark.image_id is not None
        return trustmark, self._match(rgb, self.store.ids() if ids is None else ids, trials=1)

    def _match(self, rgb: np.ndarray, ids: list[int], trials: int, aligned: bool = False) -> LayerResult:
        with self.engines.lock:
            logits = self.engines.pixelseal.read([rgb])
        match = match_pixelseal(self.store.key, logits, ids, trials)
        if match is None:
            return LayerResult()
        return LayerResult(match.accepted, match.image_id if match.accepted else None,
                           aligned and match.accepted, match.bit_accuracy, match.false_positive)

    def _align(self, suspect: Suspect, image_id: int) -> tuple[Record, Aligned] | None:
        record, reference = self.store.get(image_id), self.store.reference(image_id)
        if record is None or reference is None:
            return None
        with self.engines.lock:
            aligned = self.aligner.align(suspect, image_id, reference, (record.width, record.height))
        return (record, aligned) if aligned else None

    def verify(self, data: bytes) -> Report:
        rgb = flatten(load_image(data)).rgb
        ids = self.store.ids()
        trustmark, pixelseal = self._read_direct(rgb, ids)
        suspect = Suspect(rgb)
        alignment, comparison = None, LayerResult()

        if not (trustmark.found and pixelseal.found):
            known = [r.image_id for r in (pixelseal, trustmark) if r.found]
            sources = known[:1] or [row[0] for row in self.store.distinct_sources(MAX_REFERENCES)]
            matches = [m for m in (self._align(suspect, i) for i in sources) if m]
            matches.sort(key=lambda match: -match[1].inliers)
            for match in matches[:3]:
                if not trustmark.found:
                    image_id = self._read_trustmark(match[1].rgb, turns=(0,))
                    if image_id is not None:
                        trustmark = LayerResult(True, image_id, aligned=True)
                if not pixelseal.found:
                    retry = self._match(match[1].rgb, ids, trials=4, aligned=True)
                    if retry.found:
                        pixelseal = retry
                if trustmark.found or pixelseal.found:
                    alignment = match
                    break
            if matches and not (trustmark.found or pixelseal.found):
                alignment = matches[0]
                comparison = self._compare_copies(*alignment)

        image_id = next((r.image_id for r in (pixelseal, trustmark, comparison) if r.found), None)
        conflict = trustmark.found and pixelseal.found and trustmark.image_id != pixelseal.image_id
        record = self.store.get(image_id) if image_id is not None else None
        visible = VisibleResult()
        if record:
            same_source = alignment and alignment[0].source_sha256 == record.source_sha256
            if not same_source:
                alignment = self._align(suspect, image_id) or self._align(suspect.mirrored(), image_id)
            visible = self._check_visible(record, alignment[1] if alignment else None)
        return Report(image_id, record, trustmark, pixelseal, comparison, visible, conflict)

    def _layer_effects(self, visible: np.ndarray, image_id: int, settings: Settings) -> list[np.ndarray]:
        """Brightness change caused by each invisible layer that is turned on."""
        key, effects = self.store.key, []
        with self.engines.lock:
            if settings.trustmark:
                marked = self.engines.trustmark.embed(visible, trustmark_bits(key, image_id), settings.trustmark)
                effects.append(luma_difference(marked, visible))
            if settings.pixelseal:
                marked = self.engines.pixelseal.embed(visible, pixelseal_bits(key, image_id), settings.pixelseal)
                effects.append(luma_difference(marked, visible))
        return effects

    def _compare_copies(self, record: Record, aligned: Aligned) -> LayerResult:
        """Simulate every copy issued of this source and find the one whose marks best fit the suspect.

        Each candidate competes against random decoy IDs, which show how well a wrong ID fits by chance.
        """
        observed = high_pass(luma_difference(aligned.rgb, aligned.reference), 8, aligned.valid.astype(np.float32))
        observed = np.clip(observed, -12, 12)[aligned.valid]
        observed /= max(float(np.linalg.norm(observed)), 1e-6)
        height, width = aligned.reference.shape[:2]
        # The marks depend on fine detail, so simulating at the original size fits much better.
        shrink = min(1.0, MAX_SIMULATION_SIDE / max(record.width, record.height))
        original_size = (round(record.width * shrink), round(record.height * shrink))
        original = cv2.resize(aligned.reference, original_size, interpolation=cv2.INTER_CUBIC)

        def simulate(copy_id: int) -> list[np.ndarray]:
            return [cv2.resize(effect, (width, height), interpolation=cv2.INTER_AREA)
                    for effect in self._layer_effects(visible, copy_id, settings)]

        copies, best = self.store.copies(record.source_sha256), LayerResult()
        for image_id in copies:
            copy = self.store.get(image_id)
            if copy is None:  # Deleted from History while comparing copies.
                continue
            settings = Settings.from_dict(copy.settings)
            if not (settings.trustmark or settings.pixelseal):
                continue
            visible = apply_visible(original, settings.visible)
            cache_key = (record.source_sha256, json.dumps(copy.settings, sort_keys=True))
            if self._decoys is None or self._decoys[0] != cache_key:
                effects = [simulate(secrets.randbits(32)) for _ in range(DECOYS)]
                self._decoys = (cache_key, [np.stack(layer).astype(np.float16) for layer in zip(*effects)])
            scores = [
                _decoy_z(observed, candidate[aligned.valid], decoys[:, aligned.valid].astype(np.float32))
                for candidate, decoys in zip(simulate(image_id), self._decoys[1])
            ]
            combined = sum(scores) / np.sqrt(len(scores))
            false_positive = min(1.0, float(stats.norm.sf(combined)) * len(copies))
            if best.false_positive is None or false_positive < best.false_positive:
                accepted = false_positive <= MAX_COMPARISON_FALSE_POSITIVE
                best = LayerResult(accepted, image_id if accepted else None, True, None, false_positive)
        return best

    @staticmethod
    def _check_visible(record: Record, aligned: Aligned | None) -> VisibleResult:
        settings = VisibleSettings(**record.settings["visible"])
        if not settings.enabled or aligned is None:
            return VisibleResult(text=settings.text if settings.enabled else None)
        size = (record.width, record.height)
        score = visible_pattern_score(aligned, settings, size)
        confirmed = score >= PATTERN_Z_THRESHOLD
        text_px = font_px(size, settings) * aligned.scale
        return VisibleResult(True, confirmed, score, settings.text, text_px,
                             confirmed and text_px >= READABLE_FONT_PX)


def _decoy_z(observed: np.ndarray, candidate: np.ndarray, decoys: np.ndarray) -> float:
    """Correlation of the candidate with the suspect, as a normal score relative to the decoys."""
    mean = decoys.mean(axis=0)

    def correlate(effect: np.ndarray) -> np.ndarray:
        centred = effect - mean
        return centred @ observed / np.maximum(np.linalg.norm(centred, axis=-1), 1e-6)

    background = correlate(decoys)
    n = len(decoys)
    t = (correlate(candidate) - background.mean()) / (background.std(ddof=1) * np.sqrt(1 + 1 / n) + 1e-12)
    return float(np.clip(stats.norm.isf(stats.t.sf(t, n - 1)), -10, 10))
