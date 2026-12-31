"""Source tile pairing, deterministic train/validation split and image decoding."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image

from .utils import file_sha256, require

TIFF = {".tif", ".tiff"}
FORMATS = TIFF | {".png", ".jpg", ".jpeg", ".bmp"}


def _files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in FORMATS)


def _pairs(images: Path, masks: Path) -> list[tuple[Path, Path]]:
    lookup = {}
    for p in _files(masks):
        require(p.stem not in lookup, f"Ambiguous mask stem: {p.stem}")
        lookup[p.stem] = p
    pairs = []
    used = set()
    for image in _files(images):
        stem = image.stem
        keys = (stem, stem + "_mask", stem + "_label", stem.replace("image", "mask"))
        label = next((lookup[k] for k in keys if k in lookup), None)
        require(label is not None, f"No mask for {image.name}")
        require(label not in used, f"Repeated mask for {image.name}")
        used.add(label)
        pairs.append((image, label))
    # Explicit string ordering also keeps the same tile IDs across operating systems.
    return sorted(pairs, key=lambda pair: pair[0].name)


def read_rgb(path: Path) -> np.ndarray:
    if path.suffix.lower() not in TIFF:
        with Image.open(path) as image:
            return np.array(image.convert("RGB"), dtype=np.uint8)
    with rasterio.open(path) as src:
        bands = [min(i, src.count) for i in (1, 2, 3)]
        arr = src.read(bands).transpose(1, 2, 0).astype(np.float32)
    if arr.max() <= 255:
        return np.clip(arr, 0, 255).astype(np.uint8)
    rgb = np.empty_like(arr, dtype=np.uint8)
    for channel in range(3):
        plane = arr[:, :, channel]
        lo, hi = np.percentile(plane, [1, 99])
        rgb[:, :, channel] = np.clip((plane - lo) / (max(hi, lo + 1e-6) - lo) * 255, 0, 255)
    return rgb


def read_mask(path: Path) -> np.ndarray:
    if path.suffix.lower() in TIFF:
        with rasterio.open(path) as src:
            arr = src.read(1)
    else:
        with Image.open(path) as image:
            arr = np.array(image.convert("L"))
    return (arr > (127 if arr.max() > 1 else 0)).astype(np.uint8)


def _pair_digest(pair: tuple[Path, Path]) -> bytes:
    image, mask = pair
    return (image.name + "\0" + file_sha256(image) + file_sha256(mask)).encode()


class Tiles:
    """Tile indices refer to the full sorted list, including after the split."""

    def __init__(self, images: Path, masks: Path):
        self.pairs = _pairs(images, masks)
        require(len(self.pairs) >= 5, "Expected at least five source image/mask pairs.")
        self.names = [p.name for p, _ in self.pairs]
        order = np.random.RandomState(42).permutation(len(self.pairs))
        boundary = max(1, int(0.15 * len(order)))
        self.val_idx, self.tr_idx = order[:boundary], order[boundary:]
        digest = sha256()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for part in pool.map(_pair_digest, self.pairs):
                digest.update(part)
        self.fingerprint = digest.hexdigest()

    def image(self, index: int) -> np.ndarray:
        path = self.pairs[index][0]
        rgb = read_rgb(path)
        require(rgb.shape == (512, 512, 3), f"Expected a 512 x 512 RGB tile: {path.name}")
        return np.ascontiguousarray(rgb)

    def mask(self, index: int) -> np.ndarray:
        mask = read_mask(self.pairs[index][1])
        if mask.shape != (512, 512):
            mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)
        return mask

    def get(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        return self.image(index), self.mask(index)
