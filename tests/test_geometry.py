import math

import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import gaussian_filter

from hc18.geometry.ellipse_fit import Ellipse, ellipse_points, fit_direct, fit_ransac
from hc18.geometry.hc import hadlock_ga_weeks, ramanujan_perimeter, trimester_from_ga
from hc18.geometry.polar_dp import trace_contour


def _angle_diff(t1, t2):
    d = abs(t1 - t2) % math.pi
    return min(d, math.pi - d)


def test_ramanujan_is_exact_for_circle():
    assert math.isclose(ramanujan_perimeter(7.0, 7.0), 2 * math.pi * 7.0, rel_tol=1e-12)


def test_ramanujan_matches_numeric_perimeter():
    a, b = 60.0, 45.0
    t = np.linspace(0, 2 * np.pi, 200001)
    numeric = trapezoid(np.hypot(a * np.sin(t), b * np.cos(t)), t)
    assert math.isclose(ramanujan_perimeter(a, b), numeric, rel_tol=1e-6)


def test_direct_fit_recovers_rotated_ellipses():
    for theta in (0.0, 0.3, 1.2, 2.5):
        true = Ellipse(210.0, 140.0, 80.0, 55.0, theta)
        e = fit_direct(ellipse_points(true, 100))
        assert e is not None
        assert abs(e.cx - true.cx) < 1e-6 and abs(e.cy - true.cy) < 1e-6
        assert abs(e.a - true.a) < 1e-6 and abs(e.b - true.b) < 1e-6
        assert _angle_diff(e.theta, true.theta) < 1e-6


def test_ransac_ignores_30_percent_outliers():
    rng = np.random.default_rng(1)
    true = Ellipse(200.0, 150.0, 90.0, 70.0, 0.7)
    inl = ellipse_points(true, 140) + rng.normal(0, 0.5, (140, 2))
    out = rng.uniform([50, 20], [350, 280], (60, 2))
    e, mask = fit_ransac(np.vstack([inl, out]), n_iter=400, threshold=2.0, rng=rng)
    assert e is not None
    assert abs(e.cx - true.cx) < 1 and abs(e.cy - true.cy) < 1
    assert abs(e.a - true.a) < 1 and abs(e.b - true.b) < 1
    assert mask[:140].mean() > 0.9


def test_polar_dp_bridges_a_gap_in_the_skull():
    h, w = 300, 400
    true = Ellipse(200.0, 150.0, 100.0, 80.0, 0.0)
    prob = np.zeros((h, w), np.float32)
    pts = ellipse_points(true, 2000)
    keep = ~((pts[:, 1] > 150) & (pts[:, 0] > 200))  # remove one quadrant (shadow)
    xi, yi = np.round(pts[keep]).astype(int).T
    prob[yi, xi] = 1.0
    prob = gaussian_filter(prob, 1.5)  # skull band, like a classifier output
    prob /= prob.max()
    contour, score = trace_contour(prob, 205, 145, r_min=1, r_max=140, n_angles=180, n_radii=280)
    e, inliers = fit_ransac(contour[score > 0.1], threshold=2.0)
    assert e is not None and abs(e.a - 100) < 2 and abs(e.b - 80) < 2
    assert abs(e.cx - 200) < 2 and abs(e.cy - 150) < 2


def test_hadlock_and_trimesters():
    assert trimester_from_ga(hadlock_ga_weeks(60)) == 1  # ~12 weeks
    assert trimester_from_ga(hadlock_ga_weeks(180)) == 2  # ~20 weeks
    assert trimester_from_ga(hadlock_ga_weeks(320)) == 3  # ~36 weeks
