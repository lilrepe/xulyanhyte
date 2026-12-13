"""Batch augmentation on the training device (GPU on Colab, so 2 vCPUs are no bottleneck).

Geometric: horizontal flip, rotation, scaling and translation, applied identically to image
and mask with one affine warp. Intensity (image only): brightness, contrast, gamma, noise.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _uniform(n: int, lo: float, hi: float, device, gen) -> torch.Tensor:
    return torch.rand(n, device=device, generator=gen) * (hi - lo) + lo


def augment(img: torch.Tensor, mask: torch.Tensor, cfg, gen: torch.Generator | None = None):
    """img, mask: (B, 1, H, W) float in [0, 1]. Returns augmented copies."""
    b, _, h, w = img.shape
    dev = img.device
    ang = _uniform(b, -cfg.rotate_deg, cfg.rotate_deg, dev, gen) * math.pi / 180
    zoom = _uniform(b, cfg.scale[0], cfg.scale[1], dev, gen)
    flip = torch.where(torch.rand(b, device=dev, generator=gen) < cfg.hflip, -1.0, 1.0)
    tx = _uniform(b, -cfg.translate, cfg.translate, dev, gen) * 2
    ty = _uniform(b, -cfg.translate, cfg.translate, dev, gen) * 2
    c, s = torch.cos(ang), torch.sin(ang)
    # affine_grid works in normalised coordinates; rescale so that the rotation is a true
    # rotation in pixel space on a non-square image: A = D^-1 R D / zoom, D = diag(w, h) / 2.
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0] = c * flip / zoom
    theta[:, 0, 1] = -s * (h / w) / zoom
    theta[:, 1, 0] = s * (w / h) * flip / zoom
    theta[:, 1, 1] = c / zoom
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, list(img.shape), align_corners=False)
    img = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mask = F.grid_sample(mask, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    bright = _uniform(b, -cfg.brightness, cfg.brightness, dev, gen).view(b, 1, 1, 1)
    contrast = _uniform(b, cfg.contrast[0], cfg.contrast[1], dev, gen).view(b, 1, 1, 1)
    gamma = _uniform(b, cfg.gamma[0], cfg.gamma[1], dev, gen).view(b, 1, 1, 1)
    mean = img.mean(dim=(2, 3), keepdim=True)
    img = ((img - mean) * contrast + mean + bright).clamp(0, 1) ** gamma
    if cfg.noise_std > 0:
        img = img + torch.randn(img.shape, device=dev, generator=gen) * cfg.noise_std
    return img.clamp(0, 1), mask.clamp(0, 1)
