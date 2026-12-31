"""Construct the validation pool, estimate the reference CDF and freeze G2."""

from __future__ import annotations

import hashlib
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .data import Tiles
from .g2 import GRID, select_threshold
from .inference import TiledInfer, binarize, f16r
from .utils import file_sha256, require, write_csv, write_json

logger = logging.getLogger(__name__)
REGIONS = {
    "0005131200": "E106.3",
    "0005015227": "E109.6",
    "0004090528": "E119.7",
    "0005056787": "E119.7",
}
CDF_SAMPLE = 200


def _validation_pool(tiles: Tiles) -> tuple:
    """Exclude exact training RGB duplicates before sampling validation views."""

    def digest(i):
        return hashlib.sha256(tiles.image(i)).digest()

    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = list(pool.map(digest, range(len(tiles.names))))
    training = {hashes[i] for i in tiles.tr_idx}
    seen = set(training)
    groups = {r: [] for r in sorted(set(REGIONS.values()))}
    cdf_pool = []
    for i in tiles.val_idx.tolist():
        if hashes[i] in training:
            continue
        cdf_pool.append(i)
        tag = re.search(r"L1A(\d+)_", tiles.names[i])
        if not tag or tag[1] not in REGIONS or hashes[i] in seen:
            continue
        image = tiles.image(i)
        if (image == image[0, 0]).all() or not image.any(axis=2).all():
            continue
        seen.add(hashes[i])
        groups[REGIONS[tag[1]]].append(i)

    # Preserve split order, including naturally occurring negatives in the first half.
    regions = {}
    for name, ids in groups.items():
        middle = (len(ids) + 1) // 2
        background = [i for i in ids[middle:] if not tiles.mask(i).any()]
        require(background, f"{name} needs pure background tiles. Check the L1A identifiers.")
        regions[name] = {"natural": ids[:middle], "background": background}
    require(len(cdf_pool) >= CDF_SAMPLE, "The validation CDF needs at least 200 eligible tiles.")
    cdf_ids = np.random.RandomState(0).choice(cdf_pool, CDF_SAMPLE, replace=False)
    return regions, cdf_ids.tolist()


def _cdf(images) -> np.ndarray:
    hist = np.zeros((3, 256), np.float64)
    for image in images:
        for k in range(3):
            hist[k] += np.bincount(image[..., k].ravel(), minlength=256)
    return hist.cumsum(1) / hist.sum(1, keepdims=True)


def _negative_crop(image: np.ndarray, index: int) -> np.ndarray:
    size = image.shape[0]
    rng = np.random.default_rng(np.random.SeedSequence([index, size]))
    rotated = np.rot90(image, 1 if rng.integers(2) else 3)
    side = int(rng.integers(int(np.ceil(size * 0.125 / 0.18)), size + 1))
    y, x = rng.integers(0, size - side + 1, size=2)
    return np.ascontiguousarray(rotated[y : y + side, x : x + side])


def _views(tiles, ids):
    for kind in ("natural", "background", "augmented"):
        for i in ids["background" if kind == "augmented" else kind]:
            rgb, mask = tiles.get(i)
            if kind != "natural":
                require(not mask.any(), f"Tile {i} has positive pixels in the background set.")
            if kind == "augmented":
                rgb = _negative_crop(rgb, i)
            small = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)
            truth = cv2.resize(mask.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
            yield kind, small, truth >= 0.5


def _region_counts(tiles, name, ids, engine, cdf):
    views = list(_views(tiles, ids))
    local = _cdf(rgb for kind, rgb, _ in views if kind != "augmented")
    lut = np.stack([np.interp(local[k], cdf[k], np.arange(256)).astype(np.uint8) for k in range(3)])
    counts = np.zeros((len(GRID), 5), dtype=np.int64)
    positives = sum(int(mask.sum()) for _, _, mask in views)
    require(positives > 0, f"No positive validation pixels in {name}.")
    for start in range(0, len(views), 32):
        batch = views[start : start + 32]
        images = [rgb for _, rgb, _ in batch]
        matched = [np.stack([lut[k, rgb[..., k]] for k in range(3)], axis=-1) for rgb in images]
        for (kind, _, truth), raw, adj in zip(batch, engine.run(images), engine.run(matched)):
            prob = f16r((raw + adj) * np.float32(0.5))
            require(
                np.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1,
                "Invalid probability.",
            )
            total = int(truth.sum())
            for j, tau in enumerate(GRID):
                pred = binarize(prob, tau)
                area = np.count_nonzero(pred)
                if kind == "natural":
                    tp = np.count_nonzero(pred & truth)
                    counts[j, :3] += (tp, area - tp, total - tp)
                else:
                    counts[j, 3 if kind == "background" else 4] += area
        logger.info("%s: %d/%d views", name, start + len(batch), len(views))
    for tau, (tp, fp, fn, bg, aug) in zip(GRID, counts.tolist()):
        yield dict(
            region=name,
            threshold=float(tau),
            tp=tp,
            fp=fp,
            fn=fn,
            background_fp=bg,
            augmented_fp=aug,
            negative_pixels=len(views) * 64 * 64 - positives,
        )


def calibrate(tiles: Tiles, engine: TiledInfer, checkpoint_hash: str, output: Path) -> dict:
    """Freeze a decision from the source split used for checkpoint selection."""
    regions, cdf_ids = _validation_pool(tiles)
    cdf = _cdf(tiles.image(i) for i in cdf_ids)
    rows = []
    for name, ids in regions.items():
        rows.extend(_region_counts(tiles, name, ids, engine, cdf))
    result = {"threshold": select_threshold(rows)}
    write_csv(output / "source_counts.csv", rows)
    write_json(
        output / "split.json", dict(regions=regions, cdf_ids=cdf_ids, shared_with_selection=True)
    )
    result.update(
        checkpoint_sha256=checkpoint_hash,
        dataset_sha256=tiles.fingerprint,
        source_counts_sha256=file_sha256(output / "source_counts.csv"),
        cdf=cdf.tolist(),
    )
    write_json(output / "frozen.json", result)
    return result
