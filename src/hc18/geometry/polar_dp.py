"""Skull contour tracing by dynamic programming in polar coordinates.

Around a candidate head centre, the probability map is resampled on an (angle, radius)
grid. The skull is then one radius per angle; dynamic programming finds the path with the
highest total probability whose radius changes by at most ``max_jump`` samples between
neighbouring angles (a smoothness prior). This bridges gaps where the skull is faint or
hidden by an acoustic shadow.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates


def polar_resample(
    img: np.ndarray, cx: float, cy: float, r_min: float, r_max: float, n_angles: int, n_radii: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (polar image [n_angles, n_radii], angles, radii)."""
    angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    radii = np.linspace(r_min, r_max, n_radii)
    xs = cx + np.outer(np.cos(angles), radii)
    ys = cy + np.outer(np.sin(angles), radii)
    polar = map_coordinates(img.astype(np.float32), [ys, xs], order=1, mode="constant", cval=0.0)
    return polar, angles, radii


def dp_max_path(score: np.ndarray, max_jump: int, jump_penalty: float = 0.02) -> np.ndarray:
    """Open path (one radius index per row) maximising the summed score.

    ``jump_penalty`` (per radius sample) makes the path keep its radius where the image
    has no evidence, instead of drifting inside a shadowed gap.
    """
    n_rows, n_cols = score.shape
    acc = score[0].astype(np.float64).copy()
    back = np.zeros((n_rows, n_cols), dtype=np.int32)
    cols = np.arange(n_cols)
    for i in range(1, n_rows):
        best = np.full(n_cols, -np.inf)
        arg = np.zeros(n_cols, dtype=np.int32)
        for d in sorted(range(-max_jump, max_jump + 1), key=abs):  # ties -> smallest jump
            src = cols + d
            ok = (src >= 0) & (src < n_cols)
            cand = np.full(n_cols, -np.inf)
            cand[ok] = acc[src[ok]] - jump_penalty * abs(d)
            better = cand > best
            best[better] = cand[better]
            arg[better] = src[better]
        acc = best + score[i]
        back[i] = arg
    path = np.zeros(n_rows, dtype=np.int32)
    path[-1] = int(np.argmax(acc))
    for i in range(n_rows - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def dp_closed_path(score: np.ndarray, max_jump: int, jump_penalty: float = 0.02) -> np.ndarray:
    """Approximately closed contour: run the open DP over the angles twice around and keep
    the middle lap, so the path is not biased by where the angle sequence starts."""
    n = score.shape[0]
    path2 = dp_max_path(np.vstack([score, score]), max_jump, jump_penalty)
    start = n // 2
    mid = path2[start : start + n]
    return np.roll(mid, start)  # back to angle order 0..n-1


def trace_contour(
    prob: np.ndarray,
    cx: float,
    cy: float,
    r_min: float,
    r_max: float,
    n_angles: int = 180,
    n_radii: int = 160,
    max_jump: int = 2,
    closed: bool = True,
    jump_penalty: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Trace the skull around (cx, cy). Returns (points [n_angles, 2] as x, y; per-point score)."""
    polar, angles, radii = polar_resample(prob, cx, cy, r_min, r_max, n_angles, n_radii)
    dp = dp_closed_path if closed else dp_max_path
    path = dp(polar, max_jump, jump_penalty)
    r = radii[path]
    pts = np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)])
    return pts, polar[np.arange(n_angles), path]
