"""Batch augmentation on the training device (GPU on Colab, so 2 vCPUs are no bottleneck).

Geometric: horizontal flip, rotation, scaling and translation, applied identically to image
and mask with one affine warp. Intensity (image only): brightness, contrast, gamma, noise.

Ultrasound-specific options, off by default (docs/DE_XUAT_CAI_TIEN.md, section 2):
- ``shadow_p``: with this probability, darken a wedge that starts below the probe (top centre)
  and widens with depth, like the acoustic shadow behind bone. The head boundary under it
  fades, as in the hard trimester-1 and spine-shadow cases.
- ``speckle_std``: multiplicative noise, the statistics of speckle, instead of additive noise.
With both at 0 no extra random numbers are drawn, so the batches of older runs are unchanged.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _uniform(n: int, lo: float, hi: float, device, gen) -> torch.Tensor:
    return torch.rand(n, device=device, generator=gen) * (hi - lo) + lo


def acoustic_shadow(img: torch.Tensor, cfg, gen) -> torch.Tensor:
    b, _, h, w = img.shape
    dev = img.device
    on = (torch.rand(b, device=dev, generator=gen) < cfg.shadow_p).float().view(b, 1, 1, 1)
    deg = math.pi / 180
    centre = _uniform(b, -35, 35, dev, gen).view(b, 1, 1) * deg  # direction from vertical
    half = _uniform(b, 2, 7, dev, gen).view(b, 1, 1) * deg  # half width of the wedge
    start = _uniform(b, 0.2, 0.7, dev, gen).view(b, 1, 1) * h  # depth where the shadow starts
    keep = _uniform(b, 0.15, 0.5, dev, gen).view(b, 1, 1, 1)  # intensity left in the shadow
    ys = torch.arange(h, device=dev, dtype=img.dtype).view(1, h, 1)
    xs = torch.arange(w, device=dev, dtype=img.dtype).view(1, 1, w)
    apex_y = -0.1 * h
    ang = torch.atan2(xs - w / 2, ys - apex_y)  # 0 = straight down from the probe
    depth = ys - apex_y
    soft_edge = torch.sigmoid((half - (ang - centre).abs()) / deg)  # 1 degree soft border
    soft_start = torch.sigmoid((depth - start) / (0.02 * h))
    shade = (soft_edge * soft_start).unsqueeze(1)
    return img * (1 - on * shade * (1 - keep))


def augment(img: torch.Tensor, mask: torch.Tensor, cfg, gen: torch.Generator | None = None,
            return_zoom: bool = False):  # fmt: skip
    """img, mask: (B, 1, H, W) float in [0, 1]. Returns augmented copies, and with
    ``return_zoom`` also the (B,) zoom factor (content is enlarged by it, so mm per pixel of
    the output is mm per pixel of the input divided by it)."""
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
    if getattr(cfg, "speckle_std", 0) > 0:
        img = img * (1 + torch.randn(img.shape, device=dev, generator=gen) * cfg.speckle_std)
    if getattr(cfg, "shadow_p", 0) > 0:
        img = acoustic_shadow(img, cfg, gen)
    if return_zoom:
        return img.clamp(0, 1), mask.clamp(0, 1), zoom
    return img.clamp(0, 1), mask.clamp(0, 1)
