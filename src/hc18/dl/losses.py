"""Training losses of the DL model. Everything beyond BCE + Dice is off by default.

The base loss is the per-image mean of BCE and (1 - soft Dice). Optional terms
(docs/DE_XUAT_CAI_TIEN.md, section 3):

- ``ps_weight``: weight each image by its mm per network pixel. HC error in mm is
  2*pi*(boundary error in px)*(mm per px), so the same pixel error costs up to ~8x more mm on a
  zoomed-out image. Without the weight, training treats them alike.
- ``hc_weight``: HC from the *soft* second moments of the probability map (the same moment fit
  the measurement uses, made differentiable), compared in mm with the HC of the target mask.
- ``ellipse_weight``: render the moment ellipse of the probability map as a soft mask and score
  it against the target with Dice ("render and compare"). Pushes the prediction to be an
  ellipse in the right place, not only to have the right area.
- ``levelset_weight``: an extra output channel regresses a smooth signed level function of the
  target ellipse (0 on the boundary, + inside, - outside), as in shape-aware SDF regression.

Moments: for a filled ellipse with semi-axes a >= b, the covariance of its pixel coordinates
has eigenvalues a^2/4 and b^2/4, so a = 2 sqrt(l1), b = 2 sqrt(l2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

EPS = 1e-6


@dataclass
class Moments:
    """Soft moment ellipse per image, in network pixels. Tensors of shape (B,)."""

    cx: torch.Tensor
    cy: torch.Tensor
    sxx: torch.Tensor
    syy: torch.Tensor
    sxy: torch.Tensor

    def axes(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Semi-axes a >= b."""
        half_tr = (self.sxx + self.syy) / 2
        disc = torch.sqrt(((self.sxx - self.syy) / 2) ** 2 + self.sxy**2 + EPS)
        l1 = (half_tr + disc).clamp(min=EPS)
        l2 = (half_tr - disc).clamp(min=EPS)
        return 2 * torch.sqrt(l1), 2 * torch.sqrt(l2)


def soft_moments(p: torch.Tensor) -> Moments:
    """p: (B, 1, H, W) non-negative weights (probabilities or a soft mask)."""
    _, _, h, w = p.shape
    ys = torch.arange(h, device=p.device, dtype=p.dtype).view(1, h, 1)
    xs = torch.arange(w, device=p.device, dtype=p.dtype).view(1, 1, w)
    q = p[:, 0]
    m0 = q.sum(dim=(1, 2)).clamp(min=EPS)
    cx = (q * xs).sum(dim=(1, 2)) / m0
    cy = (q * ys).sum(dim=(1, 2)) / m0
    dx = xs - cx.view(-1, 1, 1)
    dy = ys - cy.view(-1, 1, 1)
    sxx = (q * dx * dx).sum(dim=(1, 2)) / m0
    syy = (q * dy * dy).sum(dim=(1, 2)) / m0
    sxy = (q * dx * dy).sum(dim=(1, 2)) / m0
    return Moments(cx, cy, sxx, syy, sxy)


def ramanujan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return math.pi * (3 * (a + b) - torch.sqrt((3 * a + b) * (a + 3 * b) + EPS))


def normalized_radius(m: Moments, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """s(x, y) = sqrt(d^T S^-1 d) / 2 for every pixel: 1 on the moment ellipse, 0 at its centre.
    Also returns sqrt(a*b), used to turn (1 - s) into an approximate distance in pixels."""
    ys = torch.arange(h, device=m.cx.device, dtype=m.cx.dtype).view(1, h, 1)
    xs = torch.arange(w, device=m.cx.device, dtype=m.cx.dtype).view(1, 1, w)
    dx = xs - m.cx.view(-1, 1, 1)
    dy = ys - m.cy.view(-1, 1, 1)
    det = (m.sxx * m.syy - m.sxy**2).clamp(min=EPS).view(-1, 1, 1)
    q = (m.syy.view(-1, 1, 1) * dx * dx - 2 * m.sxy.view(-1, 1, 1) * dx * dy
         + m.sxx.view(-1, 1, 1) * dy * dy) / det  # fmt: skip
    s = torch.sqrt(q.clamp(min=0) + EPS) / 2
    a, b = m.axes()
    return s.unsqueeze(1), torch.sqrt(a * b).view(-1, 1, 1, 1)


def render_ellipse(m: Moments, h: int, w: int, tau_px: float = 1.0) -> torch.Tensor:
    """Soft filled ellipse (B, 1, H, W), edge width about ``tau_px`` pixels."""
    s, r = normalized_radius(m, h, w)
    return torch.sigmoid((1 - s) * r / tau_px)


def level_target(y: torch.Tensor, scale_px: float) -> torch.Tensor:
    """Smooth signed level function of the target ellipse, in (-1, 1): tanh(distance / scale)."""
    with torch.no_grad():
        s, r = normalized_radius(soft_moments(y), y.shape[2], y.shape[3])
        return torch.tanh((1 - s) * r / scale_px)


def soft_dice_per_image(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    inter = (p * y).sum(dim=(1, 2, 3))
    return (2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3)) + 1)


def bce_dice_per_image(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """(B,): BCE averaged over each image's pixels + (1 - soft Dice). Its batch mean equals
    the original bce_dice_loss."""
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none").mean(dim=(1, 2, 3))
    return bce + 1 - soft_dice_per_image(torch.sigmoid(logits), y)


def _get(cfg, key: str, default):
    return getattr(cfg, key, default) if cfg is not None else default


def total_loss(out: torch.Tensor, y: torch.Tensor, mm_per_px: torch.Tensor, cfg,
               epoch: int, mm_ref: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:  # fmt: skip
    """out: (B, 1 + n_aux, H, W) float32 logits; y: (B, 1, H, W) target in [0, 1];
    mm_per_px: (B,) mm per network pixel after augmentation; cfg: the ``loss`` block (may be
    None); mm_ref: mean mm per network pixel of the training images (for ``ps_weight``)."""
    logits = out[:, :1]
    base = bce_dice_per_image(logits, y)
    if _get(cfg, "ps_weight", False):
        weight = mm_per_px / mm_ref
        loss = (weight * base).sum() / weight.sum().clamp(min=EPS)
    else:
        loss = base.mean()
    parts = {"base": float(base.mean().detach())}

    shape_on = epoch >= int(_get(cfg, "shape_start_epoch", 0))
    hc_w = float(_get(cfg, "hc_weight", 0.0))
    ell_w = float(_get(cfg, "ellipse_weight", 0.0))
    if shape_on and (hc_w > 0 or ell_w > 0):
        p = torch.sigmoid(logits)
        mp = soft_moments(p)
        if hc_w > 0:
            my = soft_moments(y)
            hc_p = ramanujan(*mp.axes()) * mm_per_px
            hc_y = ramanujan(*my.axes()) * mm_per_px
            err = F.smooth_l1_loss(hc_p, hc_y, beta=float(_get(cfg, "hc_beta_mm", 1.0)),
                                   reduction="none")  # fmt: skip
            hc_term = (err / float(_get(cfg, "hc_scale_mm", 10.0))).mean()
            loss = loss + hc_w * hc_term
            parts["hc_mm"] = float((hc_p - hc_y).abs().mean().detach())
        if ell_w > 0:
            rendered = render_ellipse(mp, y.shape[2], y.shape[3],
                                      float(_get(cfg, "ellipse_tau_px", 1.0)))  # fmt: skip
            ell_term = (1 - soft_dice_per_image(rendered, y)).mean()
            loss = loss + ell_w * ell_term
            parts["ellipse"] = float(ell_term.detach())

    ls_w = float(_get(cfg, "levelset_weight", 0.0))
    if ls_w > 0:
        if out.shape[1] < 2:
            raise ValueError("loss.levelset_weight > 0 needs model.aux_levelset: true")
        target = level_target(y, float(_get(cfg, "levelset_scale_px", 10.0)))
        ls_term = (torch.tanh(out[:, 1:2]) - target).abs().mean()
        loss = loss + ls_w * ls_term
        parts["levelset"] = float(ls_term.detach())
    return loss, parts
