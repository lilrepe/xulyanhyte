"""Ellipse fitting: direct least squares (Fitzgibbon / Halir-Flusser) + RANSAC.

Coordinates are image pixels (x to the right, y down). An ellipse is (cx, cy, a, b, theta)
with a >= b the semi-axes and theta the angle of the a-axis from +x, in [0, pi).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Ellipse:
    cx: float
    cy: float
    a: float
    b: float
    theta: float

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Ellipse:
        return cls(**{k: float(d[k]) for k in ("cx", "cy", "a", "b", "theta")})

    def resampled(self, s: float) -> Ellipse:
        """Same ellipse on an image resized by factor ``s`` (pixel-centre convention of
        cv2.resize: x' = (x + 0.5) * s - 0.5). Use s = scale for original -> working and
        s = 1 / scale for working -> original."""
        return Ellipse(
            (self.cx + 0.5) * s - 0.5, (self.cy + 0.5) * s - 0.5, self.a * s, self.b * s, self.theta
        )


def _normalize(a: float, b: float, theta: float) -> tuple[float, float, float]:
    if b > a:
        a, b, theta = b, a, theta + math.pi / 2
    return a, b, theta % math.pi


def conic_to_ellipse(coef: np.ndarray) -> Ellipse | None:
    """Convert conic A x^2 + B xy + C y^2 + D x + E y + F = 0 to ellipse parameters."""
    A, B, C, D, E, F = (float(c) for c in coef)
    if A + C < 0:
        A, B, C, D, E, F = -A, -B, -C, -D, -E, -F
    den = B * B - 4 * A * C
    if den >= 0:  # not an ellipse
        return None
    cx = (2 * C * D - B * E) / den
    cy = (2 * A * E - B * D) / den
    num = 2 * (A * E * E + C * D * D - B * D * E + den * F)
    s = math.sqrt((A - C) ** 2 + B * B)
    q1, q2 = num * (A + C + s), num * (A + C - s)
    if q1 <= 0 or q2 <= 0:  # imaginary ellipse
        return None
    a = -math.sqrt(q1) / den
    b = -math.sqrt(q2) / den
    if abs(B) < 1e-12:
        theta = 0.0 if A < C else math.pi / 2
    else:
        theta = math.atan((C - A - s) / B)
    a, b, theta = _normalize(a, b, theta)
    return Ellipse(cx, cy, a, b, theta)


def fit_direct(points: np.ndarray) -> Ellipse | None:
    """Direct least-squares ellipse fit (Fitzgibbon 1999, Halir & Flusser 1998 stable form).

    Always returns an ellipse (never a hyperbola) when >= 5 non-degenerate points are given.
    Points are centred and scaled first for numerical stability.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 5:
        return None
    mx, my = pts.mean(axis=0)
    s = math.sqrt(((pts - (mx, my)) ** 2).sum(axis=1).mean() / 2) or 1.0
    x = (pts[:, 0] - mx) / s
    y = (pts[:, 1] - my) / s

    D1 = np.column_stack([x * x, x * y, y * y])
    D2 = np.column_stack([x, y, np.ones_like(x)])
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    try:
        T = -np.linalg.solve(S3, S2.T)
    except np.linalg.LinAlgError:
        return None
    M = S1 + S2 @ T
    M = np.array([M[2] / 2, -M[1], M[0] / 2])  # premultiply by inv(C1)
    try:
        _, vecs = np.linalg.eig(M)
    except np.linalg.LinAlgError:
        return None
    vecs = np.real(vecs)
    cond = 4 * vecs[0] * vecs[2] - vecs[1] ** 2
    idx = np.flatnonzero(cond > 0)
    if idx.size == 0:
        return None
    a1 = vecs[:, idx[0]]
    e = conic_to_ellipse(np.concatenate([a1, T @ a1]))
    if e is None:
        return None
    return Ellipse(e.cx * s + mx, e.cy * s + my, e.a * s, e.b * s, e.theta)


def ellipse_points(e: Ellipse, n: int = 360) -> np.ndarray:
    """n points on the ellipse boundary, shape (n, 2) as (x, y)."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ct, st = math.cos(e.theta), math.sin(e.theta)
    x = e.cx + e.a * np.cos(t) * ct - e.b * np.sin(t) * st
    y = e.cy + e.a * np.cos(t) * st + e.b * np.sin(t) * ct
    return np.column_stack([x, y])


def radial_residual(e: Ellipse, points: np.ndarray) -> np.ndarray:
    """Approximate point-to-ellipse distance (px), measured along the ray from the centre."""
    p = np.asarray(points, dtype=np.float64) - (e.cx, e.cy)
    ct, st = math.cos(e.theta), math.sin(e.theta)
    u = p[:, 0] * ct + p[:, 1] * st
    v = -p[:, 0] * st + p[:, 1] * ct
    r = np.hypot(u, v)
    phi = np.arctan2(v, u)
    r_ell = (e.a * e.b) / np.sqrt((e.b * np.cos(phi)) ** 2 + (e.a * np.sin(phi)) ** 2)
    return np.abs(r - r_ell)


def fit_ransac(
    points: np.ndarray,
    n_iter: int = 300,
    sample_size: int = 6,
    threshold: float = 2.0,
    rng: np.random.Generator | None = None,
) -> tuple[Ellipse | None, np.ndarray]:
    """RANSAC around ``fit_direct``: robust to edge points that belong to other structures.

    Returns the ellipse refit on the largest inlier set, and the inlier mask.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    best_mask = np.zeros(n, dtype=bool)
    if n < sample_size:
        return None, best_mask
    rng = rng or np.random.default_rng(0)
    for _ in range(n_iter):
        sample = pts[rng.choice(n, size=sample_size, replace=False)]
        e = fit_direct(sample)
        if e is None or e.b < 1:
            continue
        mask = radial_residual(e, pts) < threshold
        if mask.sum() > best_mask.sum():
            best_mask = mask
    if best_mask.sum() < 5:
        return None, best_mask
    e = fit_direct(pts[best_mask])
    if e is not None:  # one refinement round on the refit inliers
        mask = radial_residual(e, pts) < threshold
        if mask.sum() >= best_mask.sum():
            best_mask = mask
            e = fit_direct(pts[best_mask]) or e
    return e, best_mask
