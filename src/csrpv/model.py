"""CSRPV-Net with a MiT-B5 encoder, confidence gates and spectral detail fusion."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import segmentation_models_pytorch as smp
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _resize(x: Tensor, size: tuple[int, int]) -> Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class ConvBNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))


class ChannelCrossAttn(nn.Module):
    """Match channels on the regional grid and mix values at full feature resolution."""

    def __init__(self, dim: int, grid: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(grid)
        self.q = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.k = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.v = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.scale = dim**-0.5

    def forward(self, x: Tensor, regional: Tensor) -> Tensor:
        query = F.normalize(self.q(self.pool(x)).flatten(2), dim=-1)
        key = F.normalize(self.k(regional).flatten(2), dim=-1)
        value = self.v(x).flatten(2)
        attention = torch.softmax((query @ key.transpose(1, 2)) * self.scale, dim=-1)
        return self.proj((attention @ value).reshape(x.shape))


class CGRP(nn.Module):
    """Confidence-gated regional perception on a shared 16 by 16 grid."""

    def __init__(self, dim: int, levels: int, grid: int = 16):
        super().__init__()
        self.embeds = nn.ModuleList(
            nn.Sequential(nn.AdaptiveAvgPool2d(grid), nn.Conv2d(dim, dim, 1)) for _ in range(levels)
        )
        width = dim * levels
        layer = nn.TransformerEncoderLayer(
            width,
            nhead=2,
            dim_feedforward=width * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.trans = nn.TransformerEncoder(layer, num_layers=2)
        self.pos = nn.Parameter(torch.zeros(1, grid * grid, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.fuse = nn.Sequential(
            nn.Conv2d(width, dim, 1), nn.BatchNorm2d(dim), nn.LeakyReLU(0.2, inplace=True)
        )
        self.head = nn.Conv2d(dim, 1, 1)
        self.guides = nn.ModuleList(ChannelCrossAttn(dim, grid) for _ in range(levels))
        self.gate_theta = nn.Parameter(torch.full((levels,), -2.0))

    def forward(self, features: list[Tensor]) -> tuple[list[Tensor], Tensor, Tensor]:
        grid = torch.cat([embed(x) for embed, x in zip(self.embeds, features)], dim=1)
        tokens = self.trans(grid.flatten(2).transpose(1, 2) + self.pos)
        regional = self.fuse(tokens.transpose(1, 2).reshape(grid.shape))
        logits = self.head(regional)
        confidence = logits.sigmoid()

        guided = []
        for i, x in enumerate(features):
            x = x + self.guides[i](x, regional)
            gain = self.gate_theta[i].sigmoid()
            guided.append(x * (1.0 + gain * _resize(confidence, x.shape[-2:])))
        return guided, logits, confidence


class WaveletDetailEnhance(nn.Module):
    """Reconstruct the gated Haar high bands using grouped transposed convolution."""

    def __init__(self, dim: int):
        super().__init__()
        filters = 0.5 * torch.tensor(
            [
                [[1, 1], [1, 1]],  # LL
                [[-1, -1], [1, 1]],  # LH
                [[-1, 1], [-1, 1]],  # HL
                [[1, -1], [-1, 1]],  # HH
            ]
        )
        self.register_buffer("w", filters.unsqueeze(1).repeat(dim, 1, 1, 1))
        self.dim = dim
        self.sa = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, shallow: Tensor, deep: Tensor) -> Tensor:
        bands = F.conv2d(shallow, self.w, stride=2, groups=self.dim)
        batch, _, height, width = bands.shape
        ll, lh, hl, hh = bands.view(batch, self.dim, 4, height, width).unbind(2)
        pooled = F.adaptive_avg_pool2d(deep, (height, width))
        stats = torch.cat([pooled.mean(1, keepdim=True), pooled.amax(1, keepdim=True)], 1)
        gate = self.sa(stats).sigmoid()
        detail = torch.stack([torch.zeros_like(ll), lh * gate, hl * gate, hh * gate], 2)
        residual = F.conv_transpose2d(detail.flatten(1, 2), self.w, stride=2, groups=self.dim)
        if residual.shape[-2:] != shallow.shape[-2:]:
            residual = _resize(residual, shallow.shape[-2:])
        return residual


class PPM(nn.ModuleList):
    """Pyramid pooling on the deepest feature map."""

    def __init__(self, dim: int):
        super().__init__(
            nn.Sequential(nn.AdaptiveAvgPool2d(size), ConvBNAct(dim, dim // 2, 1))
            for size in (1, 2, 3, 6)
        )

    def forward(self, x: Tensor) -> list[Tensor]:
        return [_resize(branch(x), x.shape[-2:]) for branch in self]


class SDGF(nn.Module):
    """Spectral-discrepancy gated fusion at one pyramid level."""

    def __init__(self, dim: int):
        super().__init__()
        self.post_freq = nn.Sequential(nn.BatchNorm2d(dim), nn.ReLU(inplace=True))
        self.wave = WaveletDetailEnhance(dim)
        self.spec_gate = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(8, 1, 3, padding=1)
        )
        self.mix_beta = nn.Parameter(torch.zeros(1))
        self.inj_w = nn.Parameter(torch.full((1,), -1.0))
        self.refine = ConvBNAct(dim, dim)

    def _spectral_detail(self, shallow: Tensor, deep: Tensor) -> Tensor:
        left = torch.fft.fftshift(torch.fft.fft2(shallow, norm="ortho"), dim=(-2, -1))
        right = torch.fft.fftshift(torch.fft.fft2(deep, norm="ortho"), dim=(-2, -1))
        amp_l, amp_r = left.abs(), right.abs()
        phi_l, phi_r = left.angle(), right.angle()

        # Combine local magnitudes with the phase of the coarser feature map.
        spectrum = torch.polar(amp_l, phi_r)
        amplitude_gap = torch.log1p((amp_l - amp_r).abs().mean(1, keepdim=True))
        phase_gap = (phi_l - phi_r).abs().mean(1, keepdim=True) / math.pi
        alpha = self.spec_gate(torch.cat([amplitude_gap, phase_gap], 1)).sigmoid()
        spectrum = torch.fft.ifftshift(spectrum * alpha, dim=(-2, -1))
        return self.post_freq(torch.fft.ifft2(spectrum, norm="ortho").real)

    def forward(self, shallow: Tensor, deep: Tensor, confidence: Tensor) -> Tensor:
        spectral = self._spectral_detail(shallow, deep)
        wavelet = self.wave(shallow, deep)
        beta = self.mix_beta.sigmoid()
        detail = beta * spectral + (1.0 - beta) * wavelet
        detail = detail * _resize(confidence, detail.shape[-2:])
        return self.refine(shallow + deep + self.inj_w.sigmoid() * detail)


class SDGFDecoder(nn.Module):
    def __init__(self, dim: int, levels: int):
        super().__init__()
        self.ppm = PPM(dim)
        self.bottleneck = ConvBNAct(dim + len(self.ppm) * (dim // 2), dim)
        self.fusions = nn.ModuleList(SDGF(dim) for _ in range(levels - 1))
        self.fpn_bottleneck = ConvBNAct(levels * dim, dim)
        self.cls_head = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(dim, 1, 1))
        self.aux_heads = nn.ModuleList(nn.Conv2d(dim, 1, 1) for _ in range(levels))

    def forward(self, features: list[Tensor], confidence: Tensor) -> tuple[Tensor, list[Tensor]]:
        # The FFT and wavelet branches share a float32 decoder under mixed precision.
        with torch.autocast(device_type=confidence.device.type, enabled=False):
            features = [x.float() for x in features]
            confidence = confidence.float()
            deep = features[-1]
            pyramid = [self.bottleneck(torch.cat([deep] + self.ppm(deep), dim=1))]
            for i in reversed(range(len(self.fusions))):
                shallow = features[i]
                up = _resize(pyramid[0], shallow.shape[-2:])
                pyramid.insert(0, self.fusions[i](shallow, up, confidence))

            size = pyramid[0].shape[-2:]
            aligned = pyramid[:1] + [_resize(x, size) for x in pyramid[1:]]
            main = self.cls_head(self.fpn_bottleneck(torch.cat(aligned, dim=1)))
            aux = [head(x) for head, x in zip(self.aux_heads, pyramid)]
        return main, aux


class PVNet(nn.Module):
    """Photovoltaic segmentation with four encoder strides (4, 8, 16, 32)."""

    def __init__(self, encoder_weights: Optional[str] = None):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(
            "mit_b5", in_channels=3, depth=5, weights=encoder_weights
        )
        channels = self.encoder.out_channels[-4:]
        dim = 128
        self.laterals = nn.ModuleList(ConvBNAct(c, dim, 1) for c in channels)
        self.percept = CGRP(dim, len(channels))
        self.decoder = SDGFDecoder(dim, len(channels))

    def forward(self, x: Tensor):
        features = self.encoder(x)[-4:]
        lateral = [conv(f) for conv, f in zip(self.laterals, features)]
        guided, regional, confidence = self.percept(lateral)
        main, aux = self.decoder(guided, confidence)
        size = x.shape[-2:]
        main = _resize(main, size)
        if self.training:
            return {"main": main, "aux": [_resize(a, size) for a in aux], "per": regional}
        return main


def build_model(encoder_weights: Optional[str] = None) -> PVNet:
    return PVNet(encoder_weights)


def load_model(checkpoint: Path, device: torch.device) -> PVNet:
    """Load a raw v8 state dictionary without downloading encoder weights."""
    model = build_model()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
