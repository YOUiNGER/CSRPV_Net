"""Write full-scene probabilities and binary masks with a frozen G2 threshold."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import rasterio

from .inference import TiledInfer, binarize
from .splits import ROLES, SPLITS
from .utils import atomic_file, file_sha256, read_json, require, write_json

logger = logging.getLogger(__name__)


def _scene_files(folder: Path, split: str) -> dict[str, Path]:
    paths = {s: folder / f"{s}.tif" for s in SPLITS[split]}
    for path in paths.values():
        require(path.is_file(), f"Missing scene file: {path}")
    return paths


def _check_prediction(folder: Path, scene: str, frozen_hash: str) -> dict:
    record = read_json(folder / f"{scene}.json")
    require(
        record.get("role") == ROLES[scene],
        f"Scene role changed for {scene}. Use a fresh output directory.",
    )
    require(record["frozen_sha256"] == frozen_hash, f"Calibration changed for {scene}.")
    for ext in ("npy", "tif"):
        path = folder / f"{scene}.{ext}"
        require(file_sha256(path) == record[ext + "_sha256"], f"Modified prediction: {path}")
    return record


def _predict(engine, image, folder, scene, frozen):
    with rasterio.open(image) as src:
        require(
            src.count >= 3 and all(d == "uint8" for d in src.dtypes[:3]),
            f"{scene} needs three uint8 RGB bands.",
        )
        rgb = np.ascontiguousarray(src.read([1, 2, 3]).transpose(1, 2, 0))
        profile = dict(
            driver="GTiff",
            height=src.height,
            width=src.width,
            count=1,
            dtype="uint8",
            crs=src.crs,
            transform=src.transform,
            compress="deflate",
        )
        nodata = src.nodata
    tau = frozen["threshold"]
    prob = engine.predict_scene(rgb, np.asarray(frozen["cdf"], dtype=np.float64), nodata)
    with atomic_file(folder / f"{scene}.npy") as tmp:
        np.save(tmp, prob.astype(np.float16), allow_pickle=False)
    with atomic_file(folder / f"{scene}.tif") as tmp:
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.write(binarize(prob, tau), 1)
            dst.update_tags(
                scene=scene, role=ROLES[scene], g2=str(tau), checkpoint=frozen["checkpoint_sha256"]
            )


def predict(
    engine: TiledInfer, images: Path, frozen: dict, folder: Path, *, split: str = "all"
) -> None:
    """Commit calibration before reading a scene and resume at scene boundaries."""
    require(split in SPLITS, f"Unknown split: {split}")
    lock = folder / "frozen.json"
    if lock.exists():
        require(
            read_json(lock) == frozen, "This output uses another calibration. Choose a new output."
        )
    else:
        write_json(lock, frozen)
    frozen_hash = file_sha256(lock)
    for scene, image in _scene_files(images, split).items():
        image_hash = file_sha256(image)
        record = folder / f"{scene}.json"
        if record.exists():
            stored = _check_prediction(folder, scene, frozen_hash)
            require(
                stored["image_sha256"] == image_hash,
                f"Scene {scene} has changed. Choose a new output.",
            )
            logger.info("Verified existing prediction for %s", scene)
            continue
        logger.info("Predicting scene %s (%s)", scene, ROLES[scene])
        _predict(engine, image, folder, scene, frozen)
        write_json(
            record,
            dict(
                role=ROLES[scene],
                frozen_sha256=frozen_hash,
                image_sha256=image_hash,
                npy_sha256=file_sha256(folder / f"{scene}.npy"),
                tif_sha256=file_sha256(folder / f"{scene}.tif"),
            ),
        )
