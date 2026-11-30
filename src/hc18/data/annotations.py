"""Ground-truth ellipse from an HC18 annotation image (the ellipse outline drawn by the expert)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hc18.geometry.ellipse_fit import Ellipse, fit_direct


def gt_ellipse_from_mask(annot: np.ndarray) -> Ellipse:
    """Fit an ellipse through all outline pixels (original-resolution pixel coordinates)."""
    ys, xs = np.nonzero(annot > 0)
    e = fit_direct(np.column_stack([xs, ys]).astype(np.float64))
    if e is None:
        raise ValueError("annotation has no fittable ellipse outline")
    return e


def gt_ellipse(annot_path: str | Path) -> Ellipse:
    from hc18.data.dataset import read_gray

    return gt_ellipse_from_mask(read_gray(annot_path))
