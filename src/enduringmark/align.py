"""Lines a suspect image up with a stored reference, which undoes crops, rotation and scaling.

References are stored before any watermark is applied. Filling missing areas from them therefore
cannot introduce a mark that the suspect image does not contain.
"""

from __future__ import annotations

import io
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .visible import VisibleSettings, luma_effect, text_mask

REFERENCE_SIDE = 1024
MIN_INLIERS = 15
# Measured on photos: without the text scores stay below 3.5, with it they are above 7.
PATTERN_Z_THRESHOLD = 5.5


def make_reference(rgb: np.ndarray) -> bytes:
    image = Image.fromarray(rgb)
    image.thumbnail((REFERENCE_SIDE, REFERENCE_SIDE), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "WEBP", quality=85)
    return buffer.getvalue()


@dataclass
class Aligned:
    rgb: np.ndarray  # suspect pixels in the reference frame, gaps filled from the reference
    valid: np.ndarray  # True where the pixel comes from the suspect
    reference: np.ndarray
    scale: float  # suspect pixels per original pixel
    inliers: int

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())


@dataclass
class _Features:
    rgb: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray | None


def _features(rgb: np.ndarray) -> _Features:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    keypoints, descriptors = cv2.SIFT_create(4000, contrastThreshold=0.02).detectAndCompute(gray, None)
    if descriptors is not None:
        descriptors = np.sqrt(descriptors / np.maximum(descriptors.sum(1, keepdims=True), 1e-6))
    return _Features(rgb, np.float32([k.pt for k in keypoints]).reshape(-1, 2), descriptors)


class Suspect:
    def __init__(self, rgb: np.ndarray):
        side = max(rgb.shape[:2])
        self.shrink = min(1.0, 1600 / side)
        if self.shrink < 1:
            rgb = cv2.resize(rgb, None, fx=self.shrink, fy=self.shrink, interpolation=cv2.INTER_AREA)
        self.features = _features(rgb)

    def mirrored(self) -> Suspect:
        copy = object.__new__(Suspect)
        copy.shrink, copy.features = self.shrink, _features(np.ascontiguousarray(self.features.rgb[:, ::-1]))
        return copy


class Aligner:
    def __init__(self, cache_size: int = 300):
        self._cache: OrderedDict[int, _Features] = OrderedDict()
        self._cache_size = cache_size

    def _reference(self, image_id: int, data: bytes) -> _Features:
        cached = self._cache.pop(image_id, None)
        if cached is None:
            cached = _features(np.asarray(Image.open(io.BytesIO(data)).convert("RGB")))
        self._cache[image_id] = cached
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return cached

    def align(self, suspect: Suspect, image_id: int, data: bytes, original_size: tuple[int, int]) -> Aligned | None:
        reference, found = self._reference(image_id, data), suspect.features
        if reference.descriptors is None or found.descriptors is None or len(reference.descriptors) < 2:
            return None
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(found.descriptors, reference.descriptors, k=2)
        good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
        if len(good) < MIN_INLIERS:
            return None
        source = found.points[[m.queryIdx for m in good]]
        target = reference.points[[m.trainIdx for m in good]]
        matrix, inliers = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 3.0, maxIters=5000)
        if matrix is None or inliers is None or int(inliers.sum()) < MIN_INLIERS:
            return None
        determinant = float(np.linalg.det(matrix[:2, :2]))
        if not 1e-4 < determinant < 1e4 or np.abs(matrix[2, :2]).max() > 1e-3:
            return None

        height, width = reference.rgb.shape[:2]
        interpolation = cv2.INTER_AREA if determinant < 1 else cv2.INTER_CUBIC
        warped = cv2.warpPerspective(found.rgb, matrix, (width, height), flags=interpolation)
        valid = cv2.warpPerspective(np.ones(found.rgb.shape[:2], np.uint8), matrix, (width, height)) > 0
        valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if not valid.any():
            return None
        merged = np.where(valid[..., None], warped, reference.rgb)
        reference_scale = max(width, height) / max(original_size)
        scale = reference_scale / np.sqrt(determinant) / suspect.shrink
        return Aligned(merged, valid, reference.rgb, float(scale), int(inliers.sum()))


def high_pass(values: np.ndarray, sigma: float, weight: np.ndarray | None = None) -> np.ndarray:
    if weight is None:
        return values - cv2.GaussianBlur(values, (0, 0), sigma)
    norm = np.maximum(cv2.GaussianBlur(weight, (0, 0), sigma), 1e-3)
    return (values - cv2.GaussianBlur(values * weight, (0, 0), sigma) / norm) * weight


def luma_difference(changed: np.ndarray, base: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(changed, cv2.COLOR_RGB2GRAY).astype(np.float32) - cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)


def visible_pattern_score(aligned: Aligned, settings: VisibleSettings, original_size: tuple[int, int]) -> float:
    """How much better the text fits at its expected position than at other positions, in standard deviations."""
    height, width = aligned.reference.shape[:2]
    mask = cv2.resize(text_mask(original_size, settings), (width, height), interpolation=cv2.INTER_AREA)
    sigma = max(3.0, 0.5 * settings.size * min(width, height))
    observed = high_pass(luma_difference(aligned.rgb, aligned.reference), sigma, aligned.valid.astype(np.float32))
    # Clipping stops misaligned edges from drowning the faint text.
    evidence = np.clip(observed, -25, 25) * luma_effect(aligned.reference, settings)
    spectrum = np.fft.rfft2(evidence) * np.conj(np.fft.rfft2(high_pass(mask, sigma)))
    correlation = np.fft.irfft2(spectrum, s=evidence.shape)
    peak = correlation[np.ix_([-2, -1, 0, 1, 2], [-2, -1, 0, 1, 2])].max()
    return float((peak - correlation.mean()) / max(correlation.std(), 1e-6))
