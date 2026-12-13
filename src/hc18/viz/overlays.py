"""Draw predicted (red) and expert (green) ellipses on an ultrasound image."""

from __future__ import annotations

import math

import numpy as np

from hc18.geometry.ellipse_fit import Ellipse

PRED_BGR = (60, 60, 230)
GT_BGR = (60, 200, 60)


def overlay(
    img_gray: np.ndarray, pred: Ellipse | None, gt: Ellipse | None, thickness: int = 2
) -> np.ndarray:
    """RGB uint8 image with the ellipses drawn on it."""
    import cv2

    out = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    shift = 4  # sub-pixel precision for cv2 drawing
    for e, color in ((gt, GT_BGR), (pred, PRED_BGR)):
        if e is None:
            continue
        center = (round(e.cx * 2**shift), round(e.cy * 2**shift))
        axes = (round(e.a * 2**shift), round(e.b * 2**shift))
        cv2.ellipse(
            out, center, axes, math.degrees(e.theta), 0, 360, color, thickness, cv2.LINE_AA, shift
        )
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
