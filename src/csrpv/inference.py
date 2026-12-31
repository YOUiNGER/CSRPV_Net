"""Sliding-window inference and mask generation for PVNet-v8."""

from __future__ import annotations

import logging
import math
import time
from typing import NamedTuple, Optional

import cv2
import numpy as np
import torch

from .runtime import autocast

logger = logging.getLogger(__name__)

SCALES = (6, 8, 11)
TILE_SIZE = 512
BATCH_SIZE = 4
MIN_AREA = 4
FILL_HOLE = 16
MIN_NODATA_AREA = 4096


def _cubic_matrix(src: int, dst: int) -> np.ndarray:
    """Separable cubic interpolation with OpenCV's half-pixel convention."""
    matrix = np.zeros((dst, src), dtype=np.float64)
    ratio = src / dst
    a = -0.75
    for i in range(dst):
        pos = (i + 0.5) * ratio - 0.5
        left = math.floor(pos)
        f = pos - left
        w0 = ((a * (f + 1) - 5 * a) * (f + 1) + 8 * a) * (f + 1) - 4 * a
        w1 = ((a + 2) * f - (a + 3)) * f * f + 1
        w2 = ((a + 2) * (1 - f) - (a + 3)) * (1 - f) * (1 - f) + 1
        for j, weight in enumerate((w0, w1, w2, 1 - w0 - w1 - w2)):
            matrix[i, min(max(left - 1 + j, 0), src - 1)] += weight
    return matrix


def _area_matrix(src: int, dst: int) -> np.ndarray:
    """Fraction of each output pixel covered by every input pixel."""
    matrix = np.zeros((dst, src), dtype=np.float64)
    ratio = src / dst
    for i in range(dst):
        left, right = i * ratio, (i + 1) * ratio
        for j in range(math.floor(left), min(math.ceil(right), src)):
            overlap = min(right, j + 1) - max(left, j)
            if overlap > 0:
                matrix[i, j] = overlap / ratio
    return matrix


def _padding(size: int, window: int, stride: int) -> int:
    steps = max(0, math.ceil((size - window) / stride))
    return window + steps * stride - size


class _Geometry(NamedTuple):
    window: int
    stride: int
    up: torch.Tensor
    down: torch.Tensor
    weights: torch.Tensor


def _geometry(scale: int, device: torch.device) -> _Geometry:
    window = round(TILE_SIZE / scale)
    stride = window - round(128 / scale)
    axis = np.linspace(-1, 1, window)
    kernel = np.exp(-(axis**2) / (2 * 0.35**2))
    weights = np.clip(np.outer(kernel, kernel), 1e-3, 1)

    def tensor(array: np.ndarray) -> torch.Tensor:
        return torch.tensor(array, dtype=torch.float32, device=device)

    return _Geometry(
        window,
        stride,
        tensor(_cubic_matrix(window, TILE_SIZE)),
        tensor(_area_matrix(TILE_SIZE, window)),
        tensor(weights),
    )


def hist_match_to_ref(img_u8: np.ndarray, ref_cdfs: np.ndarray) -> np.ndarray:
    """Match each RGB channel to the source-domain reference distribution."""
    if ref_cdfs.shape != (3, 256):
        raise ValueError("Expected three reference CDFs with 256 entries each.")
    out = np.empty_like(img_u8)
    for c in range(3):
        counts = np.bincount(img_u8[..., c].ravel(), minlength=256)
        cdf = counts.astype(np.float64).cumsum()
        cdf /= max(cdf[-1], 1)
        lut = np.interp(cdf, ref_cdfs[c], np.arange(256)).astype(np.uint8)
        out[..., c] = lut[img_u8[..., c]]
    return out


def f16r(a: np.ndarray) -> np.ndarray:
    """Use the same probability precision during calibration and deployment."""
    return np.asarray(a, np.float32).astype(np.float16).astype(np.float32)


def _large_components(mask: np.ndarray, area: int) -> np.ndarray:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= area
    keep[0] = False
    return keep[labels]


def cleanup_fast(
    mask: np.ndarray, min_area: int = MIN_AREA, fill_hole: int = FILL_HOLE
) -> np.ndarray:
    """Remove small foreground components, then fill small background components."""
    foreground = mask.astype(bool)
    if min_area > 0:
        foreground = _large_components(foreground, min_area)
    if fill_hole > 0:
        foreground = ~_large_components(~foreground, fill_hole)
    return foreground.astype(np.uint8)


def binarize(prob: np.ndarray, tau: float) -> np.ndarray:
    """Return a 0/1 mask using the strict foreground threshold."""
    return cleanup_fast(np.asarray(prob, np.float32) > float(tau))


class TiledInfer:
    """Blend overlapping window predictions at three native-image scales."""

    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.batch_size = BATCH_SIZE
        self.geometry = {s: _geometry(s, self.device) for s in SCALES}
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(1, 3, 1, 1) * 255
        self.std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(1, 3, 1, 1) * 255

    def _forward_windows(self, crops: torch.Tensor, geom: _Geometry) -> torch.Tensor:
        # Keep interpolation in FP32 and round RGB values before normalization.
        with torch.autocast(self.device.type, enabled=False):
            x = torch.einsum("ij,bcjk,lk->bcil", geom.up, crops.float(), geom.up)
            x = (x.round_().clamp_(0, 255) - self.mean) / self.std

        views = torch.cat([x, x.flip(3), x.flip(2)], dim=0)
        scores = torch.sigmoid(self.model(views)).float()
        regular, horizontal, vertical = scores.chunk(3)
        prob = ((regular + horizontal.flip(3) + vertical.flip(2)) / 3.0)[:, 0]

        with torch.autocast(self.device.type, enabled=False):
            down = torch.einsum("ij,bjk,lk->bil", geom.down, prob, geom.down)
            return down * geom.weights

    def _one_scale(self, images: list[np.ndarray], scale: int) -> list[torch.Tensor]:
        geom = self.geometry[scale]
        window, stride = geom.window, geom.stride
        padded, totals, counts, jobs = [], [], [], []
        for i, image in enumerate(images):
            h, w = image.shape[:2]
            rgb = cv2.copyMakeBorder(
                image,
                0,
                _padding(h, window, stride),
                0,
                _padding(w, window, stride),
                cv2.BORDER_REFLECT,
            )
            height, width = rgb.shape[:2]
            padded.append(
                torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).to(self.device)
            )
            totals.append(torch.zeros((height, width), device=self.device))
            counts.append(torch.zeros_like(totals[-1]))
            jobs.extend(
                (i, y, x)
                for y in range(0, height - window + 1, stride)
                for x in range(0, width - window + 1, stride)
            )

        # A view over a single large scene avoids materializing all windows.
        grid = None
        if len(images) == 1:
            grid = padded[0].unfold(1, window, stride).unfold(2, window, stride)
            ids = torch.arange(len(jobs), device=self.device)
            rows = ids.div(grid.shape[2], rounding_mode="floor")
            cols = ids.remainder(grid.shape[2])

        start = 0
        started = time.monotonic()
        while start < len(jobs):
            stop = min(start + self.batch_size, len(jobs))
            chunk = jobs[start:stop]
            try:
                if grid is None:
                    crops = torch.stack(
                        [padded[i][:, y : y + window, x : x + window] for i, y, x in chunk]
                    )
                else:
                    crops = (
                        grid[:, rows[start:stop], cols[start:stop]].permute(1, 0, 2, 3).contiguous()
                    )
                values = self._forward_windows(crops, geom)
            except torch.cuda.OutOfMemoryError:
                if self.batch_size == 1 or self.device.type != "cuda":
                    raise
                values = None

            if values is None:
                # Release the failed batch after the exception traceback goes out of scope.
                crops = None
                self.batch_size = max(1, self.batch_size // 2)
                torch.clear_autocast_cache()
                torch.cuda.empty_cache()
                logger.warning("Retrying with %d windows per batch", self.batch_size)
                continue

            for j, (i, y, x) in enumerate(chunk):
                totals[i][y : y + window, x : x + window] += values[j]
                counts[i][y : y + window, x : x + window] += geom.weights
            start = stop
            if len(jobs) >= 2000 and (start % 2000 == 0 or start == len(jobs)):
                logger.info(
                    "Scale %d: %d/%d windows in %.0f s",
                    scale,
                    start,
                    len(jobs),
                    time.monotonic() - started,
                )

        result = []
        for image, total, count in zip(images, totals, counts):
            h, w = image.shape[:2]
            result.append(total.div_(count.clamp_min_(1e-7))[:h, :w])
        return result

    @torch.inference_mode()
    def run(self, images: list[np.ndarray]) -> list[np.ndarray]:
        """Predict unquantized FP32 probability maps for a batch of uint8 RGB arrays."""
        if not images:
            return []
        for image in images:
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
                raise ValueError("Expected a nonempty H x W x 3 uint8 RGB image.")

        # Keeping the autocast context open lets PyTorch reuse the model's cast weights.
        with autocast(self.device):
            totals = self._one_scale(images, SCALES[0])
            for scale in SCALES[1:]:
                for total, prob in zip(totals, self._one_scale(images, scale)):
                    total.add_(prob)
            return [total.div_(len(SCALES)).cpu().numpy() for total in totals]

    def predict_scene(
        self, rgb: np.ndarray, cdf: np.ndarray, nodata: Optional[float] = None
    ) -> np.ndarray:
        """Fuse RGB and histogram-matched views, then suppress large nodata regions."""
        prob = self.run([rgb])[0]
        prob += self.run([hist_match_to_ref(rgb, cdf)])[0]
        prob = f16r(prob * np.float32(0.5))
        if nodata is not None:
            missing = (rgb == nodata).all(axis=2)
            if missing.any():
                prob[_large_components(missing, MIN_NODATA_AREA)] = 0.0
        if not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
            raise ValueError("Invalid probabilities in scene prediction.")
        return prob
