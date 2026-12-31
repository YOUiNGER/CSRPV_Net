"""Device settings shared by the training and inference loops."""

from contextlib import nullcontext

import cv2
import torch


def configure_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("Choose auto, cuda or cpu.")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if device.type == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("The CUDA recipe requires a GPU with bfloat16 support.")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return device


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()
