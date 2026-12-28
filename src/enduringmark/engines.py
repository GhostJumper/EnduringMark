"""Wrappers around the two invisible watermark models. Models load on first use."""

from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .store import default_home

PIXELSEAL_URL = "https://dl.fbaipublicfiles.com/videoseal/pixelseal/checkpoint.pth"
PIXELSEAL_SHA256 = "0c5665cff20eb6ce1b5aaa7d91c19dafb418bfee32d02dd3344e4ed60d9d75bd"
PIXELSEAL_BASE_SCALE = 0.2


def pick_device() -> torch.device:
    device = os.environ.get("ENDURINGMARK_DEVICE") or os.environ.get("WATERMARK_DEVICE")
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


class TrustMarkLayer:
    def __init__(self, device: torch.device):
        from trustmark import TrustMark

        self._model = TrustMark(
            verbose=False, model_type="Q", encoding_type=TrustMark.Encoding.BCH_SUPER,
            device=str(device), loadRemover=False,
        )
        if self._model.encoder is None or self._model.decoder is None:
            raise RuntimeError("TrustMark models could not be downloaded. Check the internet connection.")

    def embed(self, rgb: np.ndarray, bits: str, strength: float) -> np.ndarray:
        marked = self._model.encode(Image.fromarray(rgb), bits, MODE="binary", WM_STRENGTH=strength)
        return np.asarray(marked.convert("RGB"))

    def read(self, rgb: np.ndarray) -> str | None:
        bits, present, _ = self._model.decode(Image.fromarray(rgb), MODE="binary")
        return bits if present else None


def _sha256(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _pixelseal_weights(models_dir: Path) -> Path:
    """Download and verify the 1.2 GB checkpoint once, then keep only the inference weights."""
    slim = models_dir / "pixelseal_weights.pth"
    if slim.exists():
        return slim
    models_dir.mkdir(parents=True, exist_ok=True)
    full = models_dir / "pixelseal_checkpoint.pth"
    if not full.exists():
        print("Downloading PixelSeal (1.2 GB, once only)...")
        partial = full.with_suffix(".part")
        urllib.request.urlretrieve(PIXELSEAL_URL, partial)
        partial.replace(full)
    if _sha256(full) != PIXELSEAL_SHA256:
        full.unlink()
        raise RuntimeError("The PixelSeal download is damaged and was deleted. Please try again.")
    state = torch.load(full, map_location="cpu", weights_only=True)["model"]
    partial = slim.with_suffix(".part")
    torch.save(state, partial)
    partial.replace(slim)
    full.unlink()
    return slim


class PixelSealLayer:
    def __init__(self, device: torch.device):
        import videoseal
        from omegaconf import OmegaConf
        from videoseal.augmentation.augmenter import get_dummy_augmenter
        from videoseal.models import Videoseal, build_embedder, build_extractor
        from videoseal.modules.jnd import JND

        # videoseal.load() needs a config folder that is not part of the installed package.
        card = OmegaConf.load(Path(videoseal.__file__).parent / "cards" / "pixelseal.yaml")
        args = card.args
        self._model = Videoseal(
            build_embedder(card.embedder.model, card.embedder.params, args.nbits, args.hidden_size_multiplier),
            build_extractor(card.extractor.model, card.extractor.params, args.img_size_proc, args.nbits),
            get_dummy_augmenter(),
            attenuation=JND(in_channels=1, out_channels=1),
            scaling_w=args.scaling_w, scaling_i=args.scaling_i, img_size=args.img_size_proc,
        )
        weights = torch.load(_pixelseal_weights(default_home() / "models"), map_location="cpu", weights_only=True)
        missing, _ = self._model.load_state_dict(weights, strict=False)
        missing = [name for name in missing if not name.startswith("attenuation.")]
        if missing:
            raise RuntimeError(f"PixelSeal weights are incomplete: {missing[:5]}")
        self._model.eval().to(device)
        self._device = device

    @torch.inference_mode()
    def embed(self, rgb: np.ndarray, bits: np.ndarray, strength: float) -> np.ndarray:
        image = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float() / 255
        self._model.blender.scaling_w = PIXELSEAL_BASE_SCALE * strength
        message = torch.from_numpy(bits)[None].to(self._device)
        marked = self._model.embed(image, message, is_video=False)["imgs_w"][0]
        return (marked * 255).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()

    @torch.inference_mode()
    def read(self, images: list[np.ndarray]) -> np.ndarray:
        """Raw decoder outputs of shape (len(images), 256)."""
        outputs = []
        for rgb in images:
            image = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float() / 255
            predictions = self._model.detect(image, is_video=False)["preds"]
            outputs.append(predictions.reshape(predictions.shape[1], -1).mean(-1)[1:].float().cpu().numpy())
        return np.stack(outputs)


class Engines:
    """Lazily loaded models, safe to share between web request threads."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self._trustmark: TrustMarkLayer | None = None
        self._pixelseal: PixelSealLayer | None = None

    @property
    def trustmark(self) -> TrustMarkLayer:
        with self.lock:
            if self._trustmark is None:
                self._trustmark = TrustMarkLayer(pick_device())
            return self._trustmark

    @property
    def pixelseal(self) -> PixelSealLayer:
        with self.lock:
            if self._pixelseal is None:
                self._pixelseal = PixelSealLayer(pick_device())
            return self._pixelseal
