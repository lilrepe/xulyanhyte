"""Explainable scoring of candidate ellipses, and the full measurement for one image."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from hc18.geometry.ellipse_fit import Ellipse, ellipse_points, fit_ransac
from hc18.geometry.hc import ramanujan_perimeter
from hc18.geometry.hypotheses import candidate_centers
from hc18.geometry.polar_dp import trace_contour


def ellipse_support(prob: np.ndarray, e: Ellipse, n: int = 360) -> float:
    """Mean skull probability along the ellipse (0..1): how well the image supports it."""
    pts = ellipse_points(e, n)
    vals = map_coordinates(prob.astype(np.float32), [pts[:, 1], pts[:, 0]], order=1, cval=0.0)
    return float(vals.mean())


def plausible(e: Ellipse, mm_per_px: float, prior) -> bool:
    """Clinical priors: axis ratio (cephalic-index-like) and HC range in mm."""
    ratio = e.b / e.a if e.a > 0 else 0.0
    hc_mm = ramanujan_perimeter(e.a, e.b) * mm_per_px
    return prior.ratio_min <= ratio <= 1.0 and prior.hc_min_mm <= hc_mm <= prior.hc_max_mm


@dataclass
class Measurement:
    ellipse: Ellipse  # in working-resolution pixels
    score: float
    support: float
    inlier_frac: float
    n_candidates: int
    fallback: bool


def measure(prob: np.ndarray, mm_per_px: float, cfg, seed: int = 0) -> Measurement:
    """Centre hypotheses -> polar DP contour -> RANSAC ellipse -> best plausible candidate.

    ``prob`` is the skull probability map in [0, 1] at working resolution and ``mm_per_px``
    the physical size of one working pixel.
    """
    rng = np.random.default_rng(seed)
    h, w = prob.shape
    r_min = max(3.0, cfg.prior.hc_min_mm / (2 * math.pi) / mm_per_px * 0.8)
    r_max = min(math.hypot(h, w) / 2, cfg.prior.hc_max_mm / (2 * math.pi) / mm_per_px * 1.25)

    centers = candidate_centers(prob, r_min, r_max, cfg.hypotheses, rng)
    best: Measurement | None = None
    any_fit: Measurement | None = None
    for cx, cy in centers:
        pts, pt_score = trace_contour(
            prob, cx, cy, r_min=1.0, r_max=r_max,
            n_angles=cfg.contour.n_angles, n_radii=cfg.contour.n_radii,
            max_jump=cfg.contour.max_jump, closed=cfg.contour.closed,
            jump_penalty=cfg.contour.jump_penalty,
        )  # fmt: skip
        keep = pt_score >= cfg.contour.min_point_prob  # drop points bridged through gaps
        if keep.sum() < 10:
            continue
        e, inliers = fit_ransac(
            pts[keep], n_iter=cfg.fit.ransac_iter, threshold=cfg.fit.ransac_threshold, rng=rng
        )
        if e is None:
            continue
        support = ellipse_support(prob, e)
        inlier_frac = float(inliers.sum() / len(pts))  # share of all angles that support it
        score = support * inlier_frac**cfg.select.inlier_weight
        m = Measurement(e, score, support, inlier_frac, len(centers), fallback=False)
        if any_fit is None or score > any_fit.score:
            any_fit = m
        if plausible(e, mm_per_px, cfg.prior) and (best is None or score > best.score):
            best = m
    if best is not None:
        return best
    if any_fit is not None:
        any_fit.fallback = True
        return any_fit
    # Nothing found: a centred circle with the median prior size (counted as a failure case).
    r = cfg.prior.hc_fallback_mm / (2 * math.pi) / mm_per_px
    return Measurement(Ellipse(w / 2, h / 2, r, r, 0.0), 0.0, 0.0, 0.0, len(centers), True)
