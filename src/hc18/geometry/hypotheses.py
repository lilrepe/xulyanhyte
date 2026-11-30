"""Candidate head centres from the skull probability map.

Several candidates are kept on purpose: a single wrong centre is the main cause of large
failures in the HC18 baseline, so later stages trace a contour around each one and the
selection step picks the best-supported ellipse.
"""

from __future__ import annotations

import numpy as np

from hc18.geometry.ellipse_fit import fit_ransac
from hc18.utils.registry import Registry

CENTERS = Registry("center method")


def _skull_points(prob: np.ndarray, threshold: float, max_points: int, rng) -> np.ndarray:
    ys, xs = np.nonzero(prob >= threshold)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    if len(pts) > max_points:
        pts = pts[rng.choice(len(pts), max_points, replace=False)]
    return pts


@CENTERS.register("hough")
def hough_centers(prob, r_min, r_max, cfg, rng) -> list[tuple[float, float]]:
    """Circular Hough transform on thresholded skull pixels (scikit-image)."""
    from skimage.transform import hough_circle, hough_circle_peaks

    edges = prob >= cfg.threshold
    if edges.sum() < 20:
        return []
    step = max(2.0, (r_max - r_min) / cfg.hough_n_radii)
    radii = np.arange(r_min, r_max, step)
    if radii.size == 0:
        return []
    acc = hough_circle(edges, radii)
    _, cx, cy, _ = hough_circle_peaks(
        acc, radii, total_num_peaks=cfg.hough_peaks, min_xdistance=5, min_ydistance=5
    )
    return [(float(x), float(y)) for x, y in zip(cx, cy, strict=True)]


@CENTERS.register("ransac")
def ransac_centers(prob, r_min, r_max, cfg, rng) -> list[tuple[float, float]]:
    """Centre of a RANSAC ellipse fitted to all thresholded skull pixels."""
    pts = _skull_points(prob, cfg.threshold, cfg.ransac_max_points, rng)
    e, _ = fit_ransac(pts, n_iter=cfg.ransac_iter, threshold=cfg.ransac_threshold, rng=rng)
    if e is None or not (r_min <= (e.a + e.b) / 2 <= r_max):
        return []
    return [(e.cx, e.cy)]


@CENTERS.register("centroid")
def centroid_center(prob, r_min, r_max, cfg, rng) -> list[tuple[float, float]]:
    """Probability-weighted centroid (cheap fallback)."""
    w = prob.astype(np.float64)
    if w.sum() <= 0:
        return []
    ys, xs = np.indices(prob.shape)
    return [(float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum()))]


def candidate_centers(prob, r_min, r_max, cfg, rng) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for name in cfg.center_methods:
        out.extend(CENTERS.get(name)(prob, r_min, r_max, cfg, rng))
    return out
