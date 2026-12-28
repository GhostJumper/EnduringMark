"""Signed payloads for the invisible layers.

TrustMark carries the 32-bit image ID plus an 8-bit keyed tag, so it can be read without the database.
PixelSeal carries HMAC-SHA256(key, ID): 256 bits that look random without the key. Detection correlates
the decoder output with the codes of all known IDs, which works far below the bit accuracy that
conventional error correction needs.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import secrets
from dataclasses import dataclass

import numpy as np

MAX_FALSE_POSITIVE = 1e-6
MIN_ASSUMED_IDS = 10_000


def new_id() -> int:
    return secrets.randbelow(2**32 - 1) + 1


def format_id(image_id: int) -> str:
    return f"{image_id:08X}"


def parse_id(text: str) -> int:
    value = int(text, 16)
    if not 0 < value < 2**32:
        raise ValueError("An ID has 1 to 8 hexadecimal digits")
    return value


def _mac(key: bytes, label: bytes, image_id: int) -> bytes:
    return hmac.new(key, label + image_id.to_bytes(4, "big"), hashlib.sha256).digest()


def trustmark_bits(key: bytes, image_id: int) -> str:
    tag = _mac(key, b"trustmark/1:", image_id)[0]
    return f"{image_id:032b}{tag:08b}"


def read_trustmark_bits(key: bytes, bits: str) -> int | None:
    if len(bits) != 40 or set(bits) - {"0", "1"}:
        return None
    image_id = int(bits[:32], 2)
    if image_id == 0 or not hmac.compare_digest(trustmark_bits(key, image_id), bits):
        return None
    return image_id


def pixelseal_bits(key: bytes, image_id: int) -> np.ndarray:
    digest = _mac(key, b"pixelseal/1:", image_id)
    return np.unpackbits(np.frombuffer(digest, np.uint8)).astype(np.float32)


@dataclass(frozen=True)
class CodeMatch:
    image_id: int
    bit_accuracy: float
    false_positive: float  # upper bound on the probability that this match is a coincidence
    accepted: bool


def match_pixelseal(key: bytes, logits: np.ndarray, image_ids: list[int], trials: int = 1) -> CodeMatch | None:
    """Best-matching known ID for one or more decoder outputs of shape (n, 256).

    The codes are pseudo-random and independent of the image. Hoeffding's inequality therefore bounds the
    chance of a coincidence, whatever the decoder outputs. The bound is multiplied by the number of guesses.
    """
    if not image_ids:
        return None
    logits = np.atleast_2d(np.asarray(logits, np.float64))
    norms = np.maximum(np.linalg.norm(logits, axis=1, keepdims=True), 1e-12)
    codes = np.stack([pixelseal_bits(key, i) for i in image_ids]) * 2 - 1
    scores = (logits / norms) @ codes.T
    row, column = np.unravel_index(scores.argmax(), scores.shape)
    score = max(float(scores[row, column]), 0.0)
    guesses = max(len(image_ids), MIN_ASSUMED_IDS) * max(trials, len(logits))
    false_positive = min(1.0, guesses * math.exp(-(score**2) / 2))
    accuracy = float(((logits[row] > 0) == (codes[column] > 0)).mean())
    return CodeMatch(image_ids[column], accuracy, false_positive, false_positive <= MAX_FALSE_POSITIVE)
