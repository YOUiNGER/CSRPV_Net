"""Source-domain image degradation and component-level color augmentation."""

from __future__ import annotations

from collections.abc import Iterator

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from .data import Tiles


class Degrade(A.ImageOnlyTransform):
    """Reduce spatial detail without resampling the segmentation mask."""

    def __init__(self, low: float, high: float, p: float = 1.0):
        super().__init__(p=p)
        self.low = low
        self.high = high

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        scale = np.random.uniform(self.low, self.high)
        h, w = img.shape[:2]
        size = (max(8, int(w * scale)), max(8, int(h * scale)))
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def jitter_foreground(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Vary brightness, hue and background contrast for individual PV components."""
    if not mask.any() or np.random.rand() > 0.6:
        return image
    out = image.astype(np.float32)
    background = image[mask == 0]
    mean = background.mean(0) if background.size else out.reshape(-1, 3).mean(0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < 4:
            continue
        # Keep complete rows so that OpenCV rounds HSV conversions consistently.
        rows = out[y : y + h]
        roi = rows[:, x : x + w]
        selected = labels[y : y + h, x : x + w] == i
        roi[selected] *= np.random.uniform(0.2, 1.15)
        if np.random.rand() < 0.5:
            rgb = np.clip(rows, 0, 255).astype(np.uint8)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + np.random.uniform(-14, 14)) % 180
            rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
            roi[selected] = rgb[:, x : x + w][selected]
        if np.random.rand() < 0.35:
            fraction = np.random.uniform(0.2, 0.6)
            roi[selected] = (1 - fraction) * roi[selected] + fraction * mean
    return np.clip(out, 0, 255).astype(np.uint8)


def transform_nodes(transform) -> Iterator:
    yield transform
    for child in getattr(transform, "transforms", ()):
        yield from transform_nodes(child)


def _transforms(seed: int) -> tuple[A.Compose, A.Compose]:
    normalize = [
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ]
    train = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=(-0.5, 0.2),
                rotate_limit=20,
                border_mode=cv2.BORDER_REFLECT,
                p=0.5,
            ),
            Degrade(0.1, 0.18),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 9), p=1.0),
                    A.MotionBlur(blur_limit=9, p=1.0),
                ],
                p=0.4,
            ),
            A.GaussNoise(p=0.3),
            A.RandomBrightnessContrast(0.35, 0.35, p=0.6),
            A.HueSaturationValue(20, 25, 20, p=0.5),
            A.RGBShift(25, 25, 25, p=0.4),
            A.ToGray(p=0.1),
            *normalize,
        ]
    )
    valid = A.Compose([Degrade(0.125, 0.125), *normalize])

    # Compose propagates its seed to all children. Seed the parent first.
    for stream, transform in enumerate((train, valid)):
        nodes = list(transform_nodes(transform))
        seeds = np.random.SeedSequence([seed, stream]).generate_state(len(nodes))
        for node, value in zip(nodes, seeds):
            node.set_random_seed(int(value))
    return train, valid


class TileDataset(Dataset):
    def __init__(self, tiles: Tiles, transform: A.Compose, training: bool):
        self.tiles = tiles
        self.indices = tiles.tr_idx if training else tiles.val_idx
        self.transform = transform
        self.training = training

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self.tiles.get(int(self.indices[index]))
        if self.training:
            image = jitter_foreground(image, mask)
        sample = self.transform(image=image, mask=mask)
        return sample["image"], sample["mask"].float().unsqueeze(0)


def loaders(tiles: Tiles, seed: int, pin_memory: bool) -> tuple[DataLoader, DataLoader]:
    train, valid = _transforms(seed)

    def make_loader(transform: A.Compose, training: bool) -> DataLoader:
        return DataLoader(
            TileDataset(tiles, transform, training),
            batch_size=4,
            shuffle=training,
            drop_last=training,
            generator=torch.Generator().manual_seed(seed),
            num_workers=0,
            pin_memory=pin_memory,
        )

    return make_loader(train, True), make_loader(valid, False)
