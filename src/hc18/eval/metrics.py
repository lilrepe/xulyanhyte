"""Per-image metrics, following the HC18 challenge: DF / ADF (mm), Dice, Hausdorff (mm)."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import directed_hausdorff

from hc18.geometry.ellipse_fit import Ellipse, ellipse_points
from hc18.geometry.hc import ramanujan_perimeter


def ellipse_mask(e: Ellipse, shape: tuple[int, int]) -> np.ndarray:
    """Filled ellipse as a boolean mask (pixel centres inside the ellipse)."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w]
    dx, dy = xs - e.cx, ys - e.cy
    ct, st = math.cos(e.theta), math.sin(e.theta)
    u = dx * ct + dy * st
    v = -dx * st + dy * ct
    return (u / e.a) ** 2 + (v / e.b) ** 2 <= 1.0


def dice(m1: np.ndarray, m2: np.ndarray) -> float:
    s = m1.sum() + m2.sum()
    return 1.0 if s == 0 else float(2.0 * np.logical_and(m1, m2).sum() / s)


def hausdorff(e1: Ellipse, e2: Ellipse, n: int = 720) -> float:
    """Symmetric Hausdorff distance between the two ellipse boundaries (same units as input)."""
    p1, p2 = ellipse_points(e1, n), ellipse_points(e2, n)
    return float(max(directed_hausdorff(p1, p2)[0], directed_hausdorff(p2, p1)[0]))


def image_metrics(
    pred: Ellipse,
    gt: Ellipse,
    shape: tuple[int, int],
    mm_per_px: float,
    hc_gt_mm: float,
    failure_mm: float = 10.0,
) -> dict:
    """All metrics for one image; ellipses are in original-resolution pixels."""
    hc_pred = ramanujan_perimeter(pred.a, pred.b) * mm_per_px
    diff = hc_pred - hc_gt_mm
    return {
        "hc_pred_mm": hc_pred,
        "hc_gt_mm": hc_gt_mm,
        "df_mm": diff,
        "adf_mm": abs(diff),
        "dice": dice(ellipse_mask(pred, shape), ellipse_mask(gt, shape)),
        "hd_mm": hausdorff(pred, gt) * mm_per_px,
        "failure": abs(diff) > failure_mm,
    }
