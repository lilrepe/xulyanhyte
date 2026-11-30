"""Training pixels for the skull classifier.

Positives: pixels within ``pos_band_px`` of the expert ellipse (so the classifier learns
exactly where annotators draw the contour, which removes the inner/outer-edge bias).
Negatives: a share of "hard" pixels close to the contour (other bright structures nearby)
plus random pixels elsewhere.
"""

from __future__ import annotations

import numpy as np

from hc18.geometry.ellipse_fit import Ellipse, radial_residual


def distance_to_ellipse(e: Ellipse, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w]
    pts = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    return radial_residual(e, pts).reshape(h, w)


def sample_pixels(feats: np.ndarray, gt: Ellipse, cfg, rng: np.random.Generator):
    """Return X (n, C) float16 and y (n,) uint8 for one image at working resolution."""
    h, w, _ = feats.shape
    dist = distance_to_ellipse(gt, (h, w)).ravel()
    pos = np.flatnonzero(dist <= cfg.pos_band_px)
    near = np.flatnonzero((dist > cfg.pos_band_px * 2) & (dist <= cfg.near_band_px))
    far = np.flatnonzero(dist > cfg.near_band_px)

    n_pos = min(len(pos), int(cfg.per_image * cfg.pos_frac))
    n_neg = cfg.per_image - n_pos
    n_near = min(len(near), int(n_neg * cfg.near_frac))
    n_far = min(len(far), n_neg - n_near)
    idx = np.concatenate(
        [
            rng.choice(pos, n_pos, replace=False),
            rng.choice(near, n_near, replace=False),
            rng.choice(far, n_far, replace=False),
        ]
    )
    y = np.concatenate([np.ones(n_pos, np.uint8), np.zeros(n_near + n_far, np.uint8)])
    return feats.reshape(-1, feats.shape[-1])[idx].astype(np.float16), y
