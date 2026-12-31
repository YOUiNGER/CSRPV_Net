"""Train the seed-42 model and select an EMA checkpoint on source validation IoU."""

from __future__ import annotations

import math
import random
import time
from itertools import islice
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .augment import loaders, transform_nodes
from .data import Tiles
from .model import build_model
from .runtime import autocast
from .utils import atomic_file, file_sha256, read_json, require, write_csv, write_json

SEED = 42
EPOCHS = 30
WARMUP = 3
LR = 6e-5
EMA_DECAY = 0.999


class SegmentationLoss(nn.Module):
    """Focal Tversky and weighted BCE with four supervised decoder outputs."""

    def __init__(self):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([5.0]))

    def main(self, logits: Tensor, target: Tensor) -> Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pos_weight)
        prob = logits.sigmoid()
        tp = (prob * target).sum((1, 2, 3))
        fp = (prob * (1 - target)).sum((1, 2, 3))
        fn = ((1 - prob) * target).sum((1, 2, 3))
        tversky = (tp + 1e-6) / (tp + 0.2 * fp + 0.8 * fn + 1e-6)
        focal = ((1 - tversky).clamp(min=1e-6) ** 0.75).mean()
        return 0.6 * focal + 0.4 * bce

    @staticmethod
    def auxiliary(logits: Tensor, target: Tensor) -> Tensor:
        prob = logits.sigmoid()
        inter = (prob * target).sum((1, 2, 3))
        union = prob.sum((1, 2, 3)) + target.sum((1, 2, 3)) - inter
        soft_iou_loss = (1 - (inter + 1.0) / (union + 1.0)).mean()
        return F.binary_cross_entropy_with_logits(logits, target) + soft_iou_loss

    def forward(self, outputs: dict, target: Tensor) -> Tensor:
        # RSD keeps both confidence paths active and gives the direct regional loss zero weight.
        main = self.main(outputs["main"], target)
        aux = outputs["aux"]
        deep = sum(self.auxiliary(x.float(), target) for x in aux) / len(aux)
        return main + 0.5 * deep


def _optimizer(model: nn.Module, device: torch.device):
    encoder, decoder = [], []
    for name, parameter in model.named_parameters():
        group = encoder if name.startswith("encoder.") else decoder
        group.append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": encoder, "lr": LR}, {"params": decoder, "lr": 5 * LR}],
        weight_decay=1e-4,
        fused=device.type == "cuda",
    )
    warm = LinearLR(optimizer, start_factor=0.1, total_iters=WARMUP)
    cosine = CosineAnnealingLR(optimizer, T_max=EPOCHS - WARMUP)
    scheduler = SequentialLR(optimizer, [warm, cosine], milestones=[WARMUP])
    return optimizer, scheduler


@torch.no_grad()
def _update_ema(ema: dict, model: nn.Module) -> None:
    for name, value in model.state_dict().items():
        if value.is_floating_point():
            ema[name].mul_(EMA_DECAY).add_(value.float(), alpha=1 - EMA_DECAY)
        else:
            ema[name].copy_(value)


def _rng_state(loaders: tuple[DataLoader, DataLoader], device: torch.device) -> dict:
    # NumPy arrays must be converted before loading with weights_only=True.
    state = np.random.get_state()
    streams = []
    for loader in loaders:
        nodes = transform_nodes(loader.dataset.transform)
        transforms = [
            (node.py_random.getstate(), node.random_generator.bit_generator.state) for node in nodes
        ]
        streams.append((loader.generator.get_state(), transforms))
    return {
        "python": random.getstate(),
        "numpy": (state[0], state[1].tolist(), *state[2:]),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "streams": streams,
    }


def _restore_rng(state: dict, loaders: tuple[DataLoader, DataLoader], device: torch.device) -> None:
    for loader, (generator, transforms) in zip(loaders, state["streams"]):
        loader.generator.set_state(generator)
        nodes = list(transform_nodes(loader.dataset.transform))
        require(len(nodes) == len(transforms), "Augmentations changed since the checkpoint.")
        for node, (py_rng, np_rng) in zip(nodes, transforms):
            node.py_random.setstate(py_rng)
            node.random_generator.bit_generator.state = np_rng
    random.setstate(state["python"])
    rng = state["numpy"]
    np.random.set_state((rng[0], np.asarray(rng[1], dtype=np.uint32), *rng[2:]))
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def _train_epoch(model, loader, loss_fn, optimizer, ema, device, steps: int) -> float:
    model.train()
    total = torch.zeros((), device=device)
    optimizer.zero_grad(set_to_none=True)
    for step, (images, masks) in enumerate(islice(loader, steps), 1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with autocast(device):
            loss = loss_fn(model(images), masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        _update_ema(ema, model)
        total += loss.detach()
        if step == 1 or step % 100 == 0 or step == steps:
            mean = (total / step).item()
            require(math.isfinite(mean), "Non-finite training loss.")
            print(f"  batch {step}/{steps}  loss {mean:.5f}", flush=True)
    return mean


@torch.no_grad()
def _validate(model, loader, loss_fn, device, steps: int) -> tuple[float, float]:
    """Average tile IoUs within each batch, then average batches equally."""
    model.eval()
    loss_sum = iou_sum = 0.0
    for images, masks in islice(loader, steps):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with autocast(device):
            logits = model(images)
        loss_sum += loss_fn.main(logits.float(), masks).item()
        pred = (logits.float().sigmoid() > 0.5).float()
        inter = (pred * masks).sum((1, 2, 3))
        union = (pred + masks - pred * masks).sum((1, 2, 3))
        iou_sum += ((inter + 1e-7) / (union + 1e-7)).mean().item()
    require(math.isfinite(loss_sum) and math.isfinite(iou_sum), "Non-finite validation metric.")
    return loss_sum / steps, iou_sum / steps


def _commit_best(output: Path, expected: str) -> Path:
    """Recover a pending best model if the previous run stopped after saving resume.pth."""
    best, pending = output / "best.pth", output / "best.pending.pth"
    if best.is_file() and file_sha256(best) == expected:
        return best
    require(pending.is_file() and file_sha256(pending) == expected, "Invalid best checkpoint.")
    pending.replace(best)
    return best


def train(
    tiles: Tiles,
    output: Path,
    device: torch.device,
    *,
    encoder_weights: Optional[str] = "imagenet",
    resume: bool = False,
    smoke: bool = False,
) -> Path:
    """Train from scratch or continue from the most recent complete epoch.

    A smoke run uses a single train and validation batch and a separate run directory.
    """
    output.mkdir(parents=True, exist_ok=True)
    checkpoint, report = output / "resume.pth", output / "train.json"
    epochs = 1 if smoke else EPOCHS
    recipe = {
        "source_sha256": tiles.fingerprint,
        "seed": SEED,
        "encoder_weights": encoder_weights,
        "device": device.type,
        "epochs": epochs,
        "smoke": smoke,
    }
    if resume and report.is_file():
        result = read_json(report)
        require(result["recipe"] == recipe, "Completed run has different data or settings.")
        return _commit_best(output, result["checkpoint_sha256"])
    if resume:
        require(checkpoint.is_file(), "No completed epoch to resume.")
    else:
        files = (checkpoint, report, output / "best.pth", output / "history.csv")
        require(not any(p.exists() for p in files), "Use resume or a fresh training directory.")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = build_model(None if resume else encoder_weights).to(device)
    loss_fn = SegmentationLoss().to(device)
    train_loader, val_loader = loaders(tiles, SEED, pin_memory=device.type == "cuda")
    require(len(train_loader) > 0 and len(val_loader) > 0, "Insufficient source tiles.")
    train_steps = 1 if smoke else len(train_loader)
    val_steps = 1 if smoke else len(val_loader)
    optimizer, scheduler = _optimizer(model, device)
    history = []
    best_iou, best_epoch, best_sha = -1.0, 0, None
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        require(state["recipe"] == recipe, "Checkpoint has different data or settings.")
        history = state["history"]
        best_iou = history[-1]["best_val_iou"]
        best_epoch = history[-1]["best_epoch"]
        best_sha = state["checkpoint_sha256"]
        _commit_best(output, best_sha)
        model.load_state_dict(state["model"], strict=True)
        ema = {k: v.to(device) for k, v in state["ema"].items()}
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        _restore_rng(state["rng"], (train_loader, val_loader), device)
        del state
    else:
        ema = {k: v.clone() for k, v in model.state_dict().items()}

    for epoch in range(len(history) + 1, epochs + 1):
        started = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch}/{epochs}  encoder lr {lr:.3g}", flush=True)
        train_loss = _train_epoch(model, train_loader, loss_fn, optimizer, ema, device, train_steps)

        # Validate EMA weights, keeping the optimizer tied to the live parameters.
        live = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema)
        val_loss, iou = _validate(model, val_loader, loss_fn, device, val_steps)
        if iou > best_iou:
            best_iou, best_epoch = iou, epoch
            pending = output / "best.pending.pth"
            torch.save(model.state_dict(), pending)
            best_sha = file_sha256(pending)
        model.load_state_dict(live)
        del live
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "encoder_lr": lr,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_iou": iou,
                "best_epoch": best_epoch,
                "best_val_iou": best_iou,
                "seconds": time.perf_counter() - started,
            }
        )
        state = {
            "recipe": recipe,
            "history": history,
            "checkpoint_sha256": best_sha,
            "model": model.state_dict(),
            "ema": ema,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": _rng_state((train_loader, val_loader), device),
        }
        with atomic_file(checkpoint) as tmp:
            torch.save(state, tmp)
        del state
        if best_epoch == epoch:
            _commit_best(output, best_sha)
        if epoch < epochs:
            write_csv(output / "history.csv", history)
        print(f"  val IoU {iou:.6f}  best {best_iou:.6f} at epoch {best_epoch}", flush=True)

    best = _commit_best(output, best_sha)
    write_csv(output / "history.csv", history)
    write_json(
        report,
        {
            "recipe": recipe,
            "history": history,
            "best_epoch": best_epoch,
            "best_val_iou": best_iou,
            "checkpoint_sha256": best_sha,
        },
    )
    return best
