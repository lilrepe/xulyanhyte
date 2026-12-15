"""Steps 3-5 of the proposal: probability map (original resolution) -> ellipse -> HC.

1. Threshold, keep the largest connected region, fill its holes.
2. Ellipse from the region's second moments: a = 2 sqrt(l1), b = 2 sqrt(l2), where l1 >= l2
   are the eigenvalues of the pixel-coordinate covariance (exact for a filled ellipse).
3. Checks: b/a, HC range, Dice(region, ellipse), region touching the image border.
   If one fails, refit with RANSAC on the region outline, leaving out points on the border,
   and flag the image for review. No region at all: a circle of ``fallback_hc_mm``.
4. The RANSAC ellipse is kept only if its HC is in ``hc_range_mm`` and its centre lies in the
   image. On a garbage outline RANSAC can return a needle ellipse (1.2 million x 1.5 px seen on
   an untrained network), which would wreck the mean ADF of a whole run; then the moment
   ellipse, which always lies within the image, is kept and the image is flagged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from hc18.eval.metrics import dice, ellipse_mask
from hc18.geometry.ellipse_fit import Ellipse, fit_ransac
from hc18.geometry.hc import ramanujan_perimeter


@dataclass
class Measurement:
    ellipse: Ellipse
    method: str  # moments | ransac | fallback
    failed_checks: list[str] = field(default_factory=list)
    region_dice: float = float("nan")

    @property
    def review(self) -> bool:
        return self.method != "moments"


def largest_region(mask: np.ndarray) -> np.ndarray:
    lab, n = ndi.label(mask)
    if n == 0:
        return mask.astype(bool)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return ndi.binary_fill_holes(lab == sizes.argmax())


def fit_moments(region: np.ndarray) -> Ellipse | None:
    ys, xs = np.nonzero(region)
    if len(xs) < 10:
        return None
    cx, cy = xs.mean(), ys.mean()
    cov = np.cov(np.vstack([xs - cx, ys - cy]), bias=True)
    vals, vecs = np.linalg.eigh(cov)  # ascending
    l2, l1 = max(vals[0], 1e-9), max(vals[1], 1e-9)
    theta = math.atan2(vecs[1, 1], vecs[0, 1]) % math.pi
    return Ellipse(float(cx), float(cy), 2 * math.sqrt(l1), 2 * math.sqrt(l2), theta)


def outline_points(region: np.ndarray) -> np.ndarray:
    """(x, y) of the region's boundary pixels, without those on the image border."""
    edge = region & ~ndi.binary_erosion(region)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = False
    ys, xs = np.nonzero(edge)
    return np.column_stack([xs, ys]).astype(np.float64)


def touches_border(region: np.ndarray) -> bool:
    return bool(region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any())


def failed_checks(e: Ellipse, region: np.ndarray, mm_per_px: float, cfg) -> tuple[list[str], float]:
    failed = []
    if e.b / e.a < cfg.ratio_min:
        failed.append("ratio")
    hc = ramanujan_perimeter(e.a, e.b) * mm_per_px
    if not cfg.hc_range_mm[0] <= hc <= cfg.hc_range_mm[1]:
        failed.append("hc_range")
    d = dice(region, ellipse_mask(e, region.shape))
    if d < cfg.region_dice_min:
        failed.append("region_dice")
    if touches_border(region):
        failed.append("border")
    return failed, d


def plausible(e: Ellipse, shape: tuple[int, int], mm_per_px: float, cfg) -> bool:
    """HC in the allowed range and centre inside the image."""
    hc = ramanujan_perimeter(e.a, e.b) * mm_per_px
    inside = 0 <= e.cx <= shape[1] - 1 and 0 <= e.cy <= shape[0] - 1
    return bool(cfg.hc_range_mm[0] <= hc <= cfg.hc_range_mm[1] and inside)


def fallback(shape: tuple[int, int], mm_per_px: float, hc_mm: float) -> Ellipse:
    r = hc_mm / (2 * math.pi) / mm_per_px
    return Ellipse((shape[1] - 1) / 2, (shape[0] - 1) / 2, r, r, 0.0)


def measure(prob: np.ndarray, mm_per_px: float, cfg, threshold: float = 0.5) -> Measurement:
    """``prob``: (h, w) head probability at the original resolution; cfg: the ``measure`` block."""
    region = largest_region(prob >= threshold)
    e = fit_moments(region)
    if e is None:
        return Measurement(
            fallback(prob.shape, mm_per_px, cfg.fallback_hc_mm), "fallback", ["empty"]
        )
    failed, d = failed_checks(e, region, mm_per_px, cfg)
    if not failed:
        return Measurement(e, "moments", [], d)
    refit, inliers = fit_ransac(outline_points(region), threshold=cfg.ransac_threshold_px)
    if refit is None or refit.b < 1 or not plausible(refit, region.shape, mm_per_px, cfg):
        return Measurement(e, "moments_unchecked", failed, d)
    # Outline pixel centres lie half a pixel inside the region's edge.
    refit = Ellipse(refit.cx, refit.cy, refit.a + 0.5, refit.b + 0.5, refit.theta)
    return Measurement(refit, "ransac", failed, d)


def hc_mm(e: Ellipse, mm_per_px: float) -> float:
    return ramanujan_perimeter(e.a, e.b) * mm_per_px
